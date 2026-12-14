"""Batch-LOAD writes for canonical_regions / canonical_decomposition_edges.

Historical context — the streaming-buffer DML blackout (2026-04-14/15):
  The ingest scripts (HRE, Glottography, ArchaeoGLOBE, etc.) wrote
  ``canonical_regions`` and ``canonical_decomposition_edges`` via
  ``bq.insert_rows_json`` — the legacy ``tabledata.insertAll`` streaming
  API.  Streaming writes sit in a per-table streaming buffer for up to
  ~90 minutes before they migrate to managed storage.  While *any* row
  in the table is in the buffer, BigQuery rejects UPDATE / DELETE /
  MERGE statements on that table (the planner conservatively fails
  DML when it cannot prove that the predicate excludes buffered rows).

  That created a 90-minute DML blackout after every ingest — including
  an inability to correct an ingested row, or to idempotently
  DELETE-then-INSERT from a second ingest.  One Glottography run
  locked canonical_regions for 90 minutes and blocked the follow-up
  HRE QID correction we did via BQ verification.

Fix: use batch LOAD jobs instead of streaming inserts.  Batch loads
write directly to managed storage.  Zero buffer, DML works immediately.

This module exposes a single helper ``batch_load_json_rows`` that
takes the same input shape as ``insert_rows_json`` but routes through
``load_table_from_file`` with NEWLINE_DELIMITED_JSON.
"""
from __future__ import annotations

import io
import json
import re
import time
import uuid
from datetime import date

import sqlglot.expressions as exp
from google.cloud import bigquery


def batch_load_json_rows(
    bq: bigquery.Client,
    table_fqn: str,
    rows: list[dict],
    *,
    write_disposition: str = bigquery.WriteDisposition.WRITE_APPEND,
) -> None:
    """Append JSON rows to a table via a batch LOAD job (no streaming buffer).

    Args:
        bq: BigQuery client.
        table_fqn: fully-qualified table name ``project.dataset.table``.
        rows: list of dicts; each dict becomes one row.  Keys must match
            the target table's column names.  NULL values can be passed
            as Python ``None``.
        write_disposition: default ``WRITE_APPEND`` (matches
            ``insert_rows_json`` semantics).  Pass ``WRITE_TRUNCATE`` to
            replace the whole table.  DML alternatives (DELETE WHERE ...
            before INSERT) work correctly with batch-loaded rows because
            they never enter a streaming buffer.
    """
    if not rows:
        return
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.NEWLINE_DELIMITED_JSON,
        write_disposition=write_disposition,
    )
    data = "\n".join(json.dumps(r, default=str) for r in rows).encode("utf-8")
    job = bq.load_table_from_file(
        io.BytesIO(data), table_fqn, job_config=job_config,
    )
    job.result()


def merge_upsert_json_rows(
    bq: bigquery.Client,
    target_table_fqn: str,
    rows: list[dict],
    *,
    merge_keys: list[str],
    delete_unmatched: bool = False,
    version_column: str | None = None,
    staging_dataset_fqn: str | None = None,
    insert_only: bool = False,
    maximum_bytes_billed: int | None = None,
    transactional_insert_fence: bool = False,
    partition_key: str | None = None,
    receipt_control_table: str | None = None,
) -> None:
    """Idempotent upsert: batch-LOAD ``rows`` into a temp staging table,
    then ``MERGE`` into ``target_table_fqn`` matching on ``merge_keys``.

    Non-destructive by design — rows in target that are absent from
    source are preserved.  Re-running with the same inputs converges
    on the same final state without duplication, without DELETE, and
    without fighting the streaming buffer.

    Why not ``DELETE + INSERT``: a failed re-run mid-flight leaves the
    table empty for that source; it also requires DML on the target,
    which fights the streaming buffer; and it gives up the ability to
    *correct* existing rows in place.

    Args:
        bq: BigQuery client.
        target_table_fqn: ``project.dataset.table``.
        rows: list of dicts.  Keys must match target-table column names.
            Every key other than those in ``merge_keys`` will be
            ``UPDATE``d on match and ``INSERT``ed on no-match.
        merge_keys: composite natural key used to match source rows to
            target rows.  For ``canonical_regions``: ``["region_id"]``.
            For ``canonical_decomposition_edges``:
            ``["parent_region_id", "child_region_id", "set_name"]``.
        version_column: optional monotonic integer column. A matched row is
            updated only when the incoming version is newer; callers must
            deduplicate source keys within their batch.
        insert_only: immutable source receipts keep the first retained row for
            a logical observation key. Replaying a later identical source
            update may not replace its original object provenance.
        transactional_insert_fence: opt-in table lock for an insert-only
            writer whose independent scheduled executions may overlap. A
            conflicting transaction fails; its source remains replayable.
        staging_dataset_fqn: optional private project.dataset for staging a
            shared target, so intermediate/replayed rows never become public.
        delete_unmatched: opt-in, default ``False``. When ``True``, target
            rows NOT present in ``rows`` are DELETED in the SAME atomic MERGE
            (``WHEN NOT MATCHED BY SOURCE THEN DELETE``) — for a FULL re-seed
            that must mirror the source exactly (e.g. the warehouse
            ``schema_embeddings`` seed, where a wide table's old whole-table
            doc must be removed once it's replaced by chunked column-group
            docs). Leave ``False`` for partial/single-source merges, which
            must preserve other sources' rows (the default contract above).

    Notes:
      * The staging table is batch-LOADed (no streaming buffer).  Once
        all writers to the target table use batch LOAD + MERGE, the
        target never accrues a streaming buffer, and MERGE always
        succeeds.
      * Staging table name carries a millisecond timestamp suffix so
        concurrent ingests don't collide.  Dropped on success.
    """
    if not rows:
        return
    if maximum_bytes_billed is not None and (type(maximum_bytes_billed) is not int or
            not 0 < maximum_bytes_billed <= 2**63 - 1):
        raise ValueError("maximum_bytes_billed must be a positive INT64")
    if transactional_insert_fence and (not insert_only or delete_unmatched or version_column is not None):
        raise ValueError("The transaction fence requires an insert-only, preserve-unmatched merge")
    if partition_key is not None and (not transactional_insert_fence or
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", partition_key)):
        raise ValueError("Partition pruning requires an exact fenced DATE column")
    if receipt_control_table is not None and (
            target_table_fqn != "collectiwise-nicer.raw_city_observations.recorded_observations" or
            receipt_control_table != "collectiwise-nicer.raw_city_observations.recorded_source_control" or
            partition_key != "dedup_day" or not insert_only or
            not {"source_id", "object_path", "object_generation", "object_sha256", "member_status"} <= set(rows[0])):
        raise ValueError("Only recorded source receipts can share the raw transaction")
    cols = list(rows[0].keys())
    if version_column is not None and version_column not in cols:
        raise ValueError("version_column must be present in every source row")
    assert merge_keys, "merge_keys must be non-empty"
    for k in merge_keys:
        assert k in cols, f"merge_key {k!r} missing from row keys {cols}"

    # Derive staging schema from target to avoid type-inference surprise.
    # The INFORMATION_SCHEMA table reference is a structured BQ identifier;
    # the only user-supplied literal is the table name, which we pass via
    # a query parameter rather than string substitution.
    project, dataset, table_name = target_table_fqn.split(".")
    schema_q = (
        "SELECT column_name, data_type FROM "
        f"`{project}.{dataset}.INFORMATION_SCHEMA.COLUMNS` "
        "WHERE table_name = @table_name"
    )
    schema_job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("table_name", "STRING", table_name),
        ]
    )
    target_schema = {
        r.column_name: r.data_type
        for r in bq.query(schema_q, job_config=schema_job_config).result()
    }
    missing = [c for c in cols if c not in target_schema]
    if missing:
        raise ValueError(
            f"rows contain columns not in target {target_table_fqn}: {missing}"
        )
    partition_days = ()
    if partition_key is not None:
        if target_schema.get(partition_key) != "DATE" or partition_key not in cols:
            raise ValueError("The partition key must be the physical DATE column")
        by_identity = {}
        days = set()
        for row in rows:
            day = row.get(partition_key)
            if type(day) is not str:
                raise ValueError("Every retained identity needs its exact DATE partition")
            try:
                if date.fromisoformat(day).isoformat() != day:
                    raise ValueError
            except ValueError:
                raise ValueError("Every retained identity needs its exact DATE partition") from None
            identity = tuple(row.get(key) for key in merge_keys)
            if identity in by_identity and by_identity[identity] != day:
                raise ValueError("One retained identity cannot occupy two DATE partitions")
            by_identity[identity] = day
            days.add(day)
        partition_days = tuple(sorted(days))

    staging_base = (staging_dataset_fqn + "." + table_name) if staging_dataset_fqn else target_table_fqn
    staging_fqn = f"{staging_base}_merge_staging_{uuid.uuid4().hex}"

    # CREATE OR REPLACE TABLE staging via sqlglot AST.
    create_stmt = exp.Create(
        this=exp.Schema(
            this=exp.to_table(staging_fqn, dialect="bigquery"),
            expressions=[
                exp.ColumnDef(
                    this=exp.to_identifier(c, quoted=True),
                    kind=exp.DataType.build(
                        target_schema[c], dialect="bigquery"
                    ),
                )
                for c in cols
            ],
        ),
        kind="TABLE",
        replace=True,
    )
    bq.query(create_stmt.sql(dialect="bigquery")).result()
    try:
        batch_load_json_rows(bq, staging_fqn, rows)

        # MERGE INTO target USING staging — built via sqlglot AST.
        update_cols = [c for c in cols if c not in merge_keys]
        target_alias, source_alias = "T", "S"
        target_tbl = exp.alias_(
            exp.to_table(target_table_fqn, dialect="bigquery"),
            alias=target_alias,
            table=True,
        )
        source_tbl = exp.alias_(
            exp.to_table(staging_fqn, dialect="bigquery"),
            alias=source_alias,
            table=True,
        )
        matches = [
                exp.EQ(
                    this=exp.column(k, table=target_alias, quoted=True),
                    expression=exp.column(k, table=source_alias, quoted=True),
                )
                for k in merge_keys
            ]
        if partition_key is not None:
            matches.extend([
                exp.EQ(this=exp.column(partition_key, table=target_alias, quoted=True),
                       expression=exp.column(partition_key, table=source_alias, quoted=True)),
                exp.In(this=exp.column(partition_key, table=target_alias, quoted=True),
                       expressions=[exp.Date(this=exp.Literal.string(day)) for day in partition_days]),
            ])
        on_clause = exp.and_(*matches)
        when_clauses: list[exp.When] = []
        if update_cols and not insert_only:
            when_clauses.append(
                exp.When(
                    matched=True,
                    condition=(exp.GT(this=exp.column(version_column, table=source_alias, quoted=True),
                                      expression=exp.column(version_column, table=target_alias, quoted=True))
                               if version_column else None),
                    then=exp.Update(
                        expressions=[
                            exp.EQ(
                                this=exp.column(
                                    c, table=target_alias, quoted=True
                                ),
                                expression=exp.column(
                                    c, table=source_alias, quoted=True
                                ),
                            )
                            for c in update_cols
                        ]
                    ),
                )
            )
        when_clauses.append(
            exp.When(
                matched=False,
                then=exp.Insert(
                    this=exp.Tuple(
                        expressions=[
                            exp.to_identifier(c, quoted=True) for c in cols
                        ]
                    ),
                    expression=exp.Tuple(
                        expressions=[
                            exp.column(c, table=source_alias, quoted=True)
                            for c in cols
                        ]
                    ),
                ),
            )
        )
        if delete_unmatched:
            # Opt-in (full re-seed only): target rows absent from source are
            # stale — delete them atomically in the SAME MERGE. Default off,
            # so partial/single-source callers keep preserve-unmatched.
            when_clauses.append(
                exp.When(matched=False, source=True, then=exp.Delete())
            )
        merge_stmt = exp.Merge(
            this=target_tbl,
            using=source_tbl,
            on=on_clause,
            whens=exp.Whens(expressions=when_clauses),
        )
        merge_sql = merge_stmt.sql(dialect="bigquery")
        if transactional_insert_fence:
            # BigQuery allows INSERT-only MERGEs to race even in transactions.
            # Its documented no-op DELETE acquires the table-level lock; a
            # competing script aborts before it can insert duplicate keys.
            if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", project) or
                    not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", dataset) or
                    not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name)):
                raise ValueError("The fenced target must be a safe physical BigQuery relation")
            target_quoted = ".".join(f"`{part}`" for part in (project, dataset, table_name))
            merge_sql = ("BEGIN TRANSACTION;\nDELETE FROM " + target_quoted +
                         " WHERE FALSE;\n" + merge_sql + ";")
            if receipt_control_table is not None:
                # The compact receipt projection is committed with its raw
                # members. It is never an independently advanced cursor.
                control = "`" + receipt_control_table + "`"
                stage = "`" + staging_fqn + "`"
                merge_sql += ("\nMERGE " + control + " AS C USING (SELECT DISTINCT "
                    "source_id, object_path, object_generation, object_sha256, "
                    "dedup_day AS retrieved_day FROM " + stage + " WHERE member_status IN "
                    "('receipt', 'empty_snapshot')) AS S ON "
                    "C.record_kind = 'receipt' AND C.source_id = S.source_id "
                    "AND C.object_path = S.object_path "
                    "AND C.object_generation = S.object_generation "
                    "AND C.object_sha256 = S.object_sha256 "
                    "AND C.retrieved_day = S.retrieved_day "
                    "WHEN NOT MATCHED THEN INSERT (record_kind, source_id, object_path, "
                    "object_generation, object_sha256, retrieved_day) VALUES "
                    "('receipt', S.source_id, S.object_path, S.object_generation, "
                    "S.object_sha256, S.retrieved_day);")
            merge_sql += "\nCOMMIT TRANSACTION;"
        merge_config = (bigquery.QueryJobConfig(maximum_bytes_billed=maximum_bytes_billed)
                        if maximum_bytes_billed is not None else None)
        if merge_config is None:
            bq.query(merge_sql).result()
        else:
            bq.query(merge_sql, job_config=merge_config).result()
    finally:
        # Use BigQuery's native table-deletion API. Rendering this cleanup as
        # SQL is unnecessary and, with the deployed sqlglot version, emitted
        # ``DROP TABLE IF EXISTS`` without the table identifier.
        bq.delete_table(staging_fqn, not_found_ok=True)
