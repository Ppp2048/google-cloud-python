# Copyright 2023 Google LLC All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from unittest import mock

from google.api_core.exceptions import Aborted
from google.protobuf import any_pb2
from google.protobuf.duration_pb2 import Duration
from google.rpc import code_pb2, status_pb2
from google.rpc.error_details_pb2 import RetryInfo

from google.cloud.spanner_dbapi import ProgrammingError
from google.cloud.spanner_dbapi.batch_dml_executor import (
    BatchDmlExecutor,
    _aborted_from_status,
    _do_batch_update_autocommit,
    run_batch_dml,
)
from google.cloud.spanner_dbapi.parsed_statement import (
    ParsedStatement,
    Statement,
    StatementType,
)
from google.cloud.spanner_v1._helpers import _extract_server_retry_delay


class TestBatchDmlExecutor(unittest.TestCase):
    @mock.patch("google.cloud.spanner_dbapi.cursor.Cursor")
    def setUp(self, mock_cursor):
        self._under_test = BatchDmlExecutor(mock_cursor)

    def test_execute_statement_non_dml_statement_type(self):
        parsed_statement = ParsedStatement(StatementType.QUERY, Statement("sql"))

        with self.assertRaises(ProgrammingError):
            self._under_test.execute_statement(parsed_statement)

    def test_execute_statement_insert_statement_type(self):
        statement = Statement("sql")

        self._under_test.execute_statement(
            ParsedStatement(StatementType.INSERT, statement)
        )

        self.assertEqual(self._under_test._statements, [statement])

    def test_execute_statement_update_statement_type(self):
        statement = Statement("sql")

        self._under_test.execute_statement(
            ParsedStatement(StatementType.UPDATE, statement)
        )

        self.assertEqual(self._under_test._statements, [statement])

    def test_run_batch_dml_aborted_preserves_transaction_and_forwards_retry_info(self):
        retry_info = RetryInfo(retry_delay=Duration(seconds=0, nanos=125_000_000))
        packed_detail = any_pb2.Any()
        packed_detail.Pack(retry_info)
        aborted_rpc_status = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Batch DML aborted",
            details=[packed_detail],
        )
        ok_rpc_status = status_pb2.Status(code=code_pb2.OK)

        transaction = mock.Mock(_transaction_id=b"tx-batch-1")
        transaction.batch_update.side_effect = [
            (aborted_rpc_status, []),
            (ok_rpc_status, [1]),
        ]
        connection = mock.Mock()
        connection._client_transaction_started = True
        connection._transaction = transaction
        connection.transaction_checkout.return_value = transaction

        observed_transactions_at_retry = []

        def fake_retry(aborted_exception=None):
            observed_transactions_at_retry.append(
                (connection._transaction, aborted_exception)
            )

        connection._transaction_helper.retry_transaction.side_effect = fake_retry

        cursor = mock.Mock()
        cursor.connection = connection
        cursor.timeout = None
        cursor._in_retry_mode = False

        run_batch_dml(cursor, [Statement("UPDATE t SET c = 1 WHERE id = 1")])

        self.assertEqual(len(observed_transactions_at_retry), 1)
        captured_transaction, captured_exception = observed_transactions_at_retry[0]
        self.assertIs(captured_transaction, transaction)
        self.assertIsInstance(captured_exception, Aborted)
        self.assertEqual(_extract_server_retry_delay(captured_exception), 0.125)

    def test_run_batch_dml_aborted_in_retry_mode_reraises_without_retrying(self):
        aborted_rpc_status = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Batch DML aborted during replay",
        )
        transaction = mock.Mock(_transaction_id=b"tx-batch-replay")
        transaction.batch_update.return_value = (aborted_rpc_status, [])
        connection = mock.Mock()
        connection._client_transaction_started = True
        connection._transaction = transaction
        connection.transaction_checkout.return_value = transaction

        cursor = mock.Mock()
        cursor.connection = connection
        cursor.timeout = None
        cursor._in_retry_mode = True

        with self.assertRaisesRegex(Aborted, "Batch DML aborted during replay"):
            run_batch_dml(cursor, [Statement("UPDATE t SET c = 1 WHERE id = 1")])

        connection._transaction_helper.retry_transaction.assert_not_called()

    def test_do_batch_update_autocommit_aborted_forwards_status_details(self):
        retry_info = RetryInfo(retry_delay=Duration(seconds=0, nanos=200_000_000))
        packed_detail = any_pb2.Any()
        packed_detail.Pack(retry_info)
        aborted_rpc_status = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Autocommit batch aborted",
            details=[packed_detail],
        )
        transaction = mock.Mock()
        transaction.batch_update.return_value = (aborted_rpc_status, [])

        with self.assertRaisesRegex(Aborted, "Autocommit batch aborted") as context:
            _do_batch_update_autocommit(
                transaction, [("UPDATE t SET c = 1 WHERE id = 1", {}, {})]
            )
        self.assertEqual(_extract_server_retry_delay(context.exception), 0.2)

    def test_aborted_from_status_ignores_non_sequence_and_string_like_details(self):
        invalid_details = [
            ("none", None),
            ("mock", mock.Mock()),
            ("str", "not-a-detail-list"),
            ("bytes", b"not-a-detail-list"),
            ("bytearray", bytearray(b"not-a-detail-list")),
            ("memoryview", memoryview(b"not-a-detail-list")),
            ("int", 123),
        ]
        for case_name, details in invalid_details:
            with self.subTest(case=case_name):
                status = mock.Mock(message="batch aborted", details=details)
                aborted_exception = _aborted_from_status(status)
                self.assertIsInstance(aborted_exception, Aborted)
                self.assertEqual(aborted_exception.message, "batch aborted")
                self.assertEqual(aborted_exception.details, [])
