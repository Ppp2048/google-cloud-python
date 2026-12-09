# Copyright 2026 Google LLC All rights reserved.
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

"""End-to-end mockserver tests for DB-API transaction retry error handling."""

from contextlib import contextmanager
from unittest import mock

from google.api_core.exceptions import Aborted
from google.protobuf import any_pb2
from google.protobuf.duration_pb2 import Duration
from google.rpc import code_pb2, status_pb2
from google.rpc.error_details_pb2 import RetryInfo
from grpc_status._common import code_to_grpc_status_code
from grpc_status.rpc_status import _Status

from google.cloud.spanner_dbapi import Connection
from google.cloud.spanner_dbapi.checksum import RETRY_ABORTED_ERROR
from google.cloud.spanner_dbapi.exceptions import ProgrammingError, RetryAborted
from google.cloud.spanner_v1 import (
    BeginTransactionRequest,
    CommitRequest,
    ExecuteBatchDmlRequest,
    ExecuteSqlRequest,
    RollbackRequest,
    TypeCode,
)
from google.cloud.spanner_v1.database_sessions_manager import TransactionType
from tests._helpers import is_multiplexed_enabled
from tests.mockserver_tests.mock_server_test_base import (
    MockServerTestBase,
    aborted_status,
    add_error,
    add_execute_streaming_sql_error,
    add_single_result,
    add_update_count,
)
from tests.mockserver_tests.mock_spanner import SpannerServicer

_BATCH_INSERT_SQL = "insert into singers (id, name) values (1, 'Some Singer')"
_UPDATE_SQL = "update singers set name = 'Updated' where id = 1"
_SELECT_SQL = "select name from singers where id = 1"


def _aborted_status_with_retry_info(
    seconds: int = 0,
    nanos: int = 0,
    *,
    use_status_details: bool = False,
) -> _Status:
    retry_info = RetryInfo(retry_delay=Duration(seconds=seconds, nanos=nanos))
    if use_status_details:
        packed_detail = any_pb2.Any()
        packed_detail.Pack(retry_info)
        error = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Transaction was aborted.",
            details=[packed_detail],
        )
        trailing_metadata = (("grpc-status-details-bin", error.SerializeToString()),)
    else:
        error = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Transaction was aborted.",
        )
        trailing_metadata = (
            ("grpc-status-details-bin", error.SerializeToString()),
            ("google.rpc.retryinfo-bin", retry_info.SerializeToString()),
        )
    return _Status(
        code=code_to_grpc_status_code(error.code),
        details=error.message,
        trailing_metadata=trailing_metadata,
    )


def _rpc_status(code: code_pb2.Code, message: str) -> _Status:
    error = status_pb2.Status(code=code, message=message)
    return _Status(
        code=code_to_grpc_status_code(error.code),
        details=error.message,
        trailing_metadata=(("grpc-status-details-bin", error.SerializeToString()),),
    )


class TestDbapiRetryHelper(MockServerTestBase):
    def setUp(self):
        super().setUp()
        add_update_count(_BATCH_INSERT_SQL, 1)
        add_update_count(_UPDATE_SQL, 1)

    def tearDown(self):
        self.spanner_service.mock_spanner._errors_list = {}
        super().tearDown()

    @contextmanager
    def _open_connection(self):
        connection = Connection(self.instance, self.database)
        connection.autocommit = False
        try:
            yield connection
        finally:
            connection.close()

    def _requests_of_type(self, request_type):
        return [
            request
            for request in self.spanner_service.requests
            if isinstance(request, request_type)
        ]

    def _previous_transaction_ids(self):
        previous_ids = []
        for request in self.spanner_service.requests:
            if isinstance(request, BeginTransactionRequest):
                previous_ids.append(
                    request.options.read_write.multiplexed_session_previous_transaction_id
                )
            elif (
                isinstance(request, (ExecuteSqlRequest, ExecuteBatchDmlRequest))
                and "begin" in request.transaction
            ):
                previous_ids.append(
                    request.transaction.begin.read_write.multiplexed_session_previous_transaction_id
                )
        return previous_ids

    def _assert_previous_transaction_ids(self, expected_multiplexed_ids):
        if is_multiplexed_enabled(TransactionType.READ_WRITE):
            self.assertEqual(self._previous_transaction_ids(), expected_multiplexed_ids)
        else:
            self.assertEqual(
                self._previous_transaction_ids(),
                [b""] * len(expected_multiplexed_ids),
            )

    def test_previously_succeeding_statement_fails_on_retry_raises_retry_aborted(self):
        """Verifies that if a statement succeeds on the initial attempt, commit
        is aborted, and replaying that statement during retry fails with a
        non-Aborted error, commit raises RetryAborted.
        """
        connection = Connection(self.instance, self.database)
        connection.autocommit = False
        try:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])
                cursor.execute(_UPDATE_SQL)
                self.assertEqual(cursor.rowcount, 1)

            add_error(SpannerServicer.Commit.__name__, aborted_status())
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _rpc_status(code_pb2.INTERNAL, "unexpected replay failure"),
            )

            with self.assertRaisesRegex(RetryAborted, RETRY_ABORTED_ERROR):
                connection.commit()
        finally:
            connection.close()

    def test_matching_grpc_error_with_different_request_ids_commits_on_retry(self):
        """Verifies retry when the application catches a failed statement and
        continues the transaction. When commit later aborts and the transaction
        is replayed, the client attaches a new request_id to each RPC, so retry
        must compare the underlying gRPC status code and message while ignoring
        request_id.
        """
        connection = Connection(self.instance, self.database)
        connection.autocommit = False
        try:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])

                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__,
                    _rpc_status(code_pb2.INVALID_ARGUMENT, "Division by zero"),
                )
                with self.assertRaises(ProgrammingError) as first_failure:
                    cursor.execute(_UPDATE_SQL)
                first_request_id = getattr(
                    first_failure.exception.__cause__, "request_id", None
                )
                self.assertIsNotNone(first_request_id)

            add_error(SpannerServicer.Commit.__name__, aborted_status())
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _rpc_status(code_pb2.INVALID_ARGUMENT, "Division by zero"),
            )
            connection.commit()

            execute_sql_requests = [
                request
                for request in self.spanner_service.requests
                if type(request).__name__ == "ExecuteSqlRequest"
            ]
            commit_requests = [
                request
                for request in self.spanner_service.requests
                if type(request).__name__ == "CommitRequest"
            ]
            self.assertEqual(len(execute_sql_requests), 2)
            self.assertEqual(len(commit_requests), 2)
        finally:
            connection.close()

    def test_different_grpc_message_on_retry_raises_retry_aborted(self):
        """Verifies retry when the application catches a failed statement, commit
        later aborts, and replaying that statement fails with the same gRPC
        status code but a different error message. Because the error message
        changed, commit must raise RetryAborted.
        """
        connection = Connection(self.instance, self.database)
        connection.autocommit = False
        try:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])

                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__,
                    _rpc_status(code_pb2.INVALID_ARGUMENT, "Division by zero"),
                )
                with self.assertRaises(ProgrammingError):
                    cursor.execute(_UPDATE_SQL)

            add_error(SpannerServicer.Commit.__name__, aborted_status())
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _rpc_status(code_pb2.INVALID_ARGUMENT, "Out of range"),
            )
            with self.assertRaisesRegex(RetryAborted, RETRY_ABORTED_ERROR):
                connection.commit()
        finally:
            connection.close()

    def test_max_internal_retries_exceeded_raises_aborted(self):
        """Verifies that when Aborted errors occur repeatedly within a single
        transaction and exceed MAX_INTERNAL_RETRIES, the client stops retrying
        and raises Aborted to the caller.
        """
        connection = Connection(self.instance, self.database)
        connection.autocommit = False
        try:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])
                cursor.execute(_UPDATE_SQL)

            add_error(SpannerServicer.Commit.__name__, aborted_status())
            add_error(SpannerServicer.ExecuteStreamingSql.__name__, aborted_status())
            add_error(SpannerServicer.ExecuteStreamingSql.__name__, aborted_status())

            with mock.patch(
                "google.cloud.spanner_dbapi.transaction_helper.MAX_INTERNAL_RETRIES", 2
            ):
                with self.assertRaises(Aborted):
                    connection.commit()
        finally:
            connection.close()

    def test_commit_repeated_aborts_retry_iteratively_and_honor_retry_info(self):
        """Verifies repeated Commit Aborted errors retry iteratively, honor each
        Commit RetryInfo delay before replaying statements, run buffered DDL only
        once, and propagate previous_transaction_id on multiplexed sessions.
        """
        add_single_result(_SELECT_SQL, "name", TypeCode.STRING, [("Updated",)])
        ddl_statement = (
            "CREATE TABLE singers (id INT64, name STRING(1024)) PRIMARY KEY (id)"
        )

        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
                self.assertEqual(cursor.rowcount, 1)
                cursor.execute(_SELECT_SQL)
                self.assertEqual(cursor.fetchall(), [("Updated",)])
                # Execute DDL after DML/SELECT so it stays buffered until commit().
                cursor.execute(ddl_statement)

            self.assertEqual(len(self.database_admin_service.requests), 0)

            for nanos in (10_000_000, 20_000_000, 30_000_000):
                add_error(
                    SpannerServicer.Commit.__name__,
                    _aborted_status_with_retry_info(nanos=nanos),
                )

            with mock.patch(
                "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
            ) as sleep_mock:
                connection.commit()

            self.assertEqual(
                sleep_mock.call_args_list,
                [mock.call(0.01), mock.call(0.02), mock.call(0.03)],
            )
            self.assertEqual(len(self.database_admin_service.requests), 1)

            commit_requests = self._requests_of_type(CommitRequest)
            self.assertEqual(len(commit_requests), 4)
            self.assertEqual(len(self._requests_of_type(ExecuteSqlRequest)), 8)

            self._assert_previous_transaction_ids(
                [b""] + [request.transaction_id for request in commit_requests[:-1]]
            )

    def test_commit_repeated_aborts_exceeding_max_retries_raises_aborted(self):
        """Verifies repeated Commit Aborted errors stop at MAX_INTERNAL_RETRIES
        without sleeping after the final abort and leave the connection clean for
        subsequent transactions.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
                self.assertEqual(cursor.rowcount, 1)

            for nanos in (10_000_000, 20_000_000, 30_000_000, 40_000_000):
                add_error(
                    SpannerServicer.Commit.__name__,
                    _aborted_status_with_retry_info(nanos=nanos),
                )

            with (
                mock.patch(
                    "google.cloud.spanner_dbapi.transaction_helper.MAX_INTERNAL_RETRIES",
                    3,
                ),
                mock.patch(
                    "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                ) as sleep_mock,
            ):
                with self.assertRaisesRegex(Aborted, "Transaction was aborted."):
                    connection.commit()

            self.assertEqual(
                sleep_mock.call_args_list,
                [mock.call(0.01), mock.call(0.02), mock.call(0.03)],
            )
            self.assertEqual(len(self._requests_of_type(CommitRequest)), 4)

            # Connection state was reset cleanly so a new transaction succeeds
            # without leaking previous_transaction_id from the aborted transaction.
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.commit()
            self.assertEqual(len(self._requests_of_type(CommitRequest)), 5)
            self.assertEqual(self._previous_transaction_ids()[-1], b"")

    def test_commit_aborted_honors_retry_info_across_encodings(self):
        """Verifies Commit Aborted carrying RetryInfo in either
        grpc-status-details-bin or google.rpc.retryinfo-bin trailer honors the
        server-supplied delay before replaying and committing.
        """
        for use_status_details in (False, True):
            with self.subTest(use_status_details=use_status_details):
                self.spanner_service.clear_requests()
                with self._open_connection() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute(_UPDATE_SQL)
                        self.assertEqual(cursor.rowcount, 1)

                    add_error(
                        SpannerServicer.Commit.__name__,
                        _aborted_status_with_retry_info(
                            nanos=50_000_000, use_status_details=use_status_details
                        ),
                    )

                    with mock.patch(
                        "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                    ) as sleep_mock:
                        connection.commit()

                    sleep_mock.assert_called_once_with(0.05)
                    self.assertEqual(len(self._requests_of_type(CommitRequest)), 2)

    def test_commit_aborted_without_retry_info_and_mid_replay_abort(self):
        """Verifies Commit Aborted without RetryInfo falls back to bounded
        jittered exponential backoff and recovers cleanly if replay also aborts.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
                self.assertEqual(cursor.rowcount, 1)

            add_error(
                SpannerServicer.Commit.__name__,
                _rpc_status(code_pb2.ABORTED, "Transaction was aborted without delay."),
            )
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _aborted_status_with_retry_info(
                    nanos=40_000_000, use_status_details=True
                ),
            )

            with (
                mock.patch(
                    "google.cloud.spanner_v1._helpers.random.random", return_value=1.0
                ),
                mock.patch(
                    "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                ) as sleep_mock,
            ):
                connection.commit()

            self.assertEqual(
                sleep_mock.call_args_list,
                [mock.call(0.02), mock.call(0.04)],
            )
            commit_requests = self._requests_of_type(CommitRequest)
            self.assertEqual(len(commit_requests), 2)
            first_transaction_id = commit_requests[0].transaction_id
            self.assertTrue(first_transaction_id)
            self._assert_previous_transaction_ids(
                [b"", first_transaction_id, first_transaction_id]
            )

    def test_execute_fetch_and_batch_dml_aborted_honor_retry_info(self):
        """Verifies Aborted errors during cursor.execute(), cursor.fetchall(),
        and cursor.executemany() (Batch DML) honor RetryInfo backoff before
        replaying and committing.
        """
        add_single_result(_SELECT_SQL, "name", TypeCode.STRING, [("Row1",), ("Row2",)])

        def run_execute_case(cursor):
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _aborted_status_with_retry_info(
                    nanos=15_000_000, use_status_details=True
                ),
            )
            cursor.execute(_UPDATE_SQL)

        def run_fetch_case(cursor):
            add_execute_streaming_sql_error(
                _SELECT_SQL,
                1,
                _aborted_status_with_retry_info(
                    nanos=25_000_000, use_status_details=True
                ),
            )
            cursor.execute(_SELECT_SQL)
            self.assertEqual(cursor.fetchall(), [("Row1",), ("Row2",)])

        def run_batch_dml_case(cursor):
            add_error(
                SpannerServicer.ExecuteBatchDml.__name__,
                _aborted_status_with_retry_info(
                    nanos=35_000_000, use_status_details=True
                ),
            )
            cursor.executemany(_BATCH_INSERT_SQL, [()])

        for case_name, action, expected_delay in (
            ("execute", run_execute_case, 0.015),
            ("fetchall", run_fetch_case, 0.025),
            ("batch_dml", run_batch_dml_case, 0.035),
        ):
            with self.subTest(case=case_name):
                self.spanner_service.clear_requests()
                with self._open_connection() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute(_UPDATE_SQL)
                        with mock.patch(
                            "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                        ) as sleep_mock:
                            action(cursor)
                    connection.commit()
                    sleep_mock.assert_called_once_with(expected_delay)
                    first_transaction_id = next(
                        request.transaction.id
                        for request in self.spanner_service.requests
                        if isinstance(
                            request, (ExecuteSqlRequest, ExecuteBatchDmlRequest)
                        )
                        and "id" in request.transaction
                    )
                    self.assertTrue(first_transaction_id)
                    self._assert_previous_transaction_ids([b"", first_transaction_id])

    def test_commit_retry_aborted_rolls_back_replayed_transaction(self):
        """Verifies that if replay starts a new Spanner transaction and then
        raises RetryAborted, commit() rolls back the newly started transaction
        so server-side locks are released immediately.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])
                cursor.execute(_UPDATE_SQL)

            add_error(SpannerServicer.Commit.__name__, aborted_status())
            add_error(
                SpannerServicer.ExecuteStreamingSql.__name__,
                _rpc_status(code_pb2.INTERNAL, "unexpected replay failure"),
            )

            with self.assertRaisesRegex(RetryAborted, RETRY_ABORTED_ERROR):
                connection.commit()

            self.assertEqual(len(self._requests_of_type(RollbackRequest)), 1)

    def test_batch_dml_in_payload_aborted_honors_retry_info_and_previous_transaction_id(
        self,
    ):
        """Verifies ExecuteBatchDml returning gRPC OK with an in-payload
        ABORTED status carrying packed RetryInfo honors the delay, replays the
        transaction with previous_transaction_id, and commits successfully.
        """
        packed_detail = any_pb2.Any()
        packed_detail.Pack(RetryInfo(retry_delay=Duration(seconds=0, nanos=45_000_000)))
        aborted_rpc_status = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Batch DML payload aborted",
            details=[packed_detail],
        )

        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
                self.spanner_service.add_batch_dml_response_status(aborted_rpc_status)
                with mock.patch(
                    "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                ) as sleep_mock:
                    cursor.executemany(_BATCH_INSERT_SQL, [()])
            connection.commit()

            sleep_mock.assert_called_once_with(0.045)
            batch_dml_requests = self._requests_of_type(ExecuteBatchDmlRequest)
            self.assertEqual(len(batch_dml_requests), 2)
            self.assertEqual(len(self._requests_of_type(CommitRequest)), 1)

            first_transaction_id = batch_dml_requests[0].transaction.id
            self.assertTrue(first_transaction_id)
            self._assert_previous_transaction_ids([b"", first_transaction_id])

    def test_execute_retry_aborted_rolls_back_replayed_transaction(self):
        """Verifies that if replay during cursor.execute() starts a new Spanner
        transaction and then raises RetryAborted, retry_transaction() rolls back
        the newly started backend transaction immediately and clears the active
        Spanner transaction flag.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(_BATCH_INSERT_SQL, [()])
                cursor.execute(_UPDATE_SQL)

                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__, aborted_status()
                )
                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__,
                    _rpc_status(code_pb2.INTERNAL, "unexpected replay failure"),
                )

                with mock.patch(
                    "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                ):
                    with self.assertRaisesRegex(RetryAborted, RETRY_ABORTED_ERROR):
                        cursor.execute(_UPDATE_SQL)

            self.assertEqual(len(self._requests_of_type(RollbackRequest)), 1)
            self.assertFalse(connection._spanner_transaction_started)

            # Subsequent rollback() does not issue a duplicate Rollback RPC.
            connection.rollback()
            self.assertEqual(len(self._requests_of_type(RollbackRequest)), 1)

    def test_batch_dml_first_statement_preserves_previous_id_across_pre_begin_abort(
        self,
    ):
        """Verifies a first-statement Batch DML that aborts after beginning a
        transaction and then aborts pre-begin on the retry preserves the
        original transaction ID across consecutive retry_transaction() calls.
        """
        aborted_rpc_status = status_pb2.Status(
            code=code_pb2.ABORTED,
            message="Batch DML payload aborted",
        )
        with self._open_connection() as connection:
            self.spanner_service.add_batch_dml_response_status(
                aborted_rpc_status, include_transaction_id=True
            )
            self.spanner_service.add_batch_dml_response_status(
                aborted_rpc_status, include_transaction_id=False
            )
            with mock.patch("google.cloud.spanner_dbapi.transaction_helper.time.sleep"):
                with connection.cursor() as cursor:
                    cursor.executemany(_BATCH_INSERT_SQL, [()])
            connection.commit()

            batch_dml_requests = self._requests_of_type(ExecuteBatchDmlRequest)
            self.assertEqual(len(batch_dml_requests), 3)
            commit_requests = self._requests_of_type(CommitRequest)
            self.assertEqual(len(commit_requests), 1)

            previous_ids = self._previous_transaction_ids()
            self.assertEqual(len(previous_ids), 3)
            self.assertEqual(previous_ids[0], b"")
            if is_multiplexed_enabled(TransactionType.READ_WRITE):
                self.assertTrue(previous_ids[1])
                self.assertEqual(previous_ids[2], previous_ids[1])
                self.assertNotEqual(previous_ids[1], commit_requests[0].transaction_id)
            else:
                self.assertEqual(previous_ids, [b"", b"", b""])

    def test_stale_cursor_abort_after_commit_does_not_leak_previous_transaction_id(
        self,
    ):
        """Verifies a mid-stream Aborted from a stale cursor after commit does
        not capture the committed transaction ID or start a retry transaction.
        """
        add_single_result(_SELECT_SQL, "name", TypeCode.STRING, [("Row1",), ("Row2",)])
        add_execute_streaming_sql_error(_SELECT_SQL, 1, aborted_status())

        with self._open_connection() as connection:
            stale_cursor = connection.cursor()
            stale_cursor.execute(_SELECT_SQL)
            connection.commit()

            with mock.patch("google.cloud.spanner_dbapi.transaction_helper.time.sleep"):
                with self.assertRaises(Aborted):
                    stale_cursor.fetchall()
            self.assertFalse(connection._spanner_transaction_started)

            self.spanner_service.clear_requests()
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.commit()
            self.assertEqual(self._previous_transaction_ids(), [b""])

    def test_stale_cursor_abort_with_active_transaction_rolls_back_and_does_not_leak(
        self,
    ):
        """Verifies a mid-stream Aborted from a cursor absent from the current
        transaction's replay map rolls back the replayed transaction and does
        not leak previous_transaction_id into the next transaction.
        """
        add_single_result(_SELECT_SQL, "name", TypeCode.STRING, [("Row1",), ("Row2",)])
        add_execute_streaming_sql_error(_SELECT_SQL, 1, aborted_status())

        with self._open_connection() as connection:
            stale_cursor = connection.cursor()
            stale_cursor.execute(_SELECT_SQL)
            connection.commit()

            with connection.cursor() as active_cursor:
                active_cursor.execute(_UPDATE_SQL)

            with mock.patch("google.cloud.spanner_dbapi.transaction_helper.time.sleep"):
                with self.assertRaises(Aborted):
                    stale_cursor.fetchall()
            self.assertEqual(len(self._requests_of_type(RollbackRequest)), 1)
            self.assertFalse(connection._spanner_transaction_started)

            self.spanner_service.clear_requests()
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.commit()
            self.assertEqual(self._previous_transaction_ids(), [b""])

    def test_transaction_after_rollback_does_not_leak_previous_transaction_id(self):
        """Verifies a transaction started after rollback does not carry the
        rolled-back transaction's ID.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.rollback()

            self.spanner_service.clear_requests()
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.commit()
            self.assertEqual(self._previous_transaction_ids(), [b""])

    def test_transaction_after_exhausted_execute_retry_without_rollback_does_not_leak(
        self,
    ):
        """Verifies exhausting MAX_INTERNAL_RETRIES during cursor.execute()
        clears the aborted retry transaction so a subsequent transaction does
        not inherit previous_transaction_id even without an explicit rollback.
        """
        with self._open_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__, aborted_status()
                )
                add_error(
                    SpannerServicer.ExecuteStreamingSql.__name__, aborted_status()
                )
                with (
                    mock.patch(
                        "google.cloud.spanner_dbapi.transaction_helper.MAX_INTERNAL_RETRIES",
                        1,
                    ),
                    mock.patch(
                        "google.cloud.spanner_dbapi.transaction_helper.time.sleep"
                    ),
                ):
                    with self.assertRaises(Aborted):
                        cursor.execute(_UPDATE_SQL)
            self.assertFalse(connection._spanner_transaction_started)

            self.spanner_service.clear_requests()
            with connection.cursor() as cursor:
                cursor.execute(_UPDATE_SQL)
            connection.commit()
            self.assertEqual(self._previous_transaction_ids(), [b""])
