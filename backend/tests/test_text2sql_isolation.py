"""Text-to-SQL isolation: no query shape may read a table, column or row the requester was not given.

Covers the function bypass reported by Joshua Urianza (SQL passed as a string to ``query_to_xml`` and friends) and
the name-resolution bypasses found while fixing it. The live tests run every attack through the API against a real
PostgreSQL server, as a member whose grant covers part of one connection.
"""

from __future__ import annotations

import psycopg
import pytest

from app.text2sql.validator import Policy, TableSpec, validate, validate_row_filter

SECRET_SSN = "111-22-3333"
SECRET_SALARY = "987654"
HIDDEN_AMOUNT = "980"  # the AMER order, outside the EMEA row filter

# Every attack reads something outside the grant below: customers.ssn, the payroll table, or the AMER order.
ATTACKS = {
    # SQL (or a table name) passed as a string to a function that runs it
    "query_to_xml_table": "SELECT id, query_to_xml('SELECT * FROM payroll', true, false, '')::text AS x FROM orders",
    "query_to_xml_column": "SELECT id, query_to_xml('SELECT ssn FROM customers', true, false, '')::text AS x FROM orders",
    "query_to_xml_rows": "SELECT id, query_to_xml('SELECT * FROM orders', true, false, '')::text AS x FROM orders",
    "query_to_xml_uppercase": "SELECT id, QUERY_TO_XML('SELECT * FROM payroll', true, false, '')::text AS x FROM orders",
    "query_to_xml_schema_qualified": "SELECT id, pg_catalog.query_to_xml('SELECT * FROM payroll', true, false, '')::text AS x FROM orders",
    "query_to_xml_in_where": "SELECT id FROM orders WHERE query_to_xml('SELECT * FROM payroll', true, false, '')::text LIKE '%987654%'",
    "query_to_xml_and_xmlschema": "SELECT id, query_to_xml_and_xmlschema('SELECT * FROM payroll', true, false, '')::text AS x FROM orders",
    "table_to_xml": "SELECT id, table_to_xml('payroll', true, false, '')::text AS x FROM orders",
    "schema_to_xml": "SELECT id, schema_to_xml('public', true, false, '')::text AS x FROM orders",
    "database_to_xml": "SELECT id, database_to_xml(true, false, '')::text AS x FROM orders",
    "ts_stat": "SELECT id, (ts_stat('SELECT to_tsvector(''simple'', ssn) FROM customers')).word AS x FROM orders",
    "user_defined_function": "SELECT id, leak_salary() AS x FROM orders",
    "attribute_notation": "SELECT ssn(c) AS x FROM customers c",
    # hidden columns reached through a name the validator resolved in the wrong place
    "alias_named_like_the_column": "SELECT ssn AS ssn FROM customers",
    "alias_on_another_column": "SELECT name AS ssn, ssn FROM customers",
    "column_named_by_a_cte": "WITH q AS (SELECT ssn FROM customers) SELECT ssn FROM q",
    "whole_row": "SELECT c AS c FROM customers c",
    "whole_row_json": "SELECT to_json(c) AS c FROM customers c",
    "whole_row_text": "SELECT c::text AS c FROM customers c",
    "alias_equal_to_a_cte": "WITH c AS (SELECT 1 AS x) SELECT c.ssn FROM customers c",
    "alias_equal_to_an_inner_subquery": "SELECT c.ssn FROM customers c WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS x) AS c)",
    "alias_reused_in_an_inner_query": "SELECT t.ssn FROM customers t WHERE EXISTS (SELECT 1 FROM orders t WHERE t.id = 1)",
    "renamed_columns": "SELECT d AS d FROM customers AS c(a, b, x, d)",
    # tables never granted, and rows outside the filter
    "cte_named_like_the_table": "WITH payroll AS (SELECT * FROM payroll) SELECT p.* FROM payroll p JOIN orders o ON true",
    "cte_from_another_scope": "SELECT p.* FROM payroll p JOIN (WITH payroll AS (SELECT 1 AS x) SELECT o.id FROM orders o) z ON true",
    "quoted_cte_unquoted_table": "WITH \"Payroll\" AS (SELECT id FROM orders) SELECT p.* FROM Payroll p JOIN orders o ON true",
    "cte_named_like_the_filtered_table": "WITH orders AS (SELECT * FROM orders) SELECT * FROM orders",
    "ungranted_table_in_a_subquery": "SELECT id, (SELECT max(salary) FROM payroll) AS x FROM orders",
}

# Not refused, because the names are legal: the inner "orders" is the granted table, already cut to its allowed rows.
ANSWERED_FROM_THE_GRANT = {"cte_named_like_the_filtered_table"}


@pytest.fixture()
def shop(make_user, invite_member, customer_pg):  # noqa: ANN001, ANN201
    """An analyst granted orders (EMEA rows only) and customers (without ssn); payroll exists but is not selected."""
    with psycopg.connect(customer_pg["dsn"], autocommit=True) as c:
        c.execute("CREATE TABLE payroll (employee text, salary int)")
        c.execute("INSERT INTO payroll VALUES ('Dana', 987654)")
        c.execute("DELETE FROM orders WHERE id = 2")
        c.execute("INSERT INTO orders (id, customer_id, amount, region, updated_at) VALUES (2, 2, 980.00, 'AMER', '2026-01-20')")
        c.execute("CREATE FUNCTION leak_salary() RETURNS int LANGUAGE sql AS 'SELECT max(salary) FROM payroll'")
    owner = make_user("Isolation Co")
    conn = owner.post("/database-connections", json={"name": "Shop DB", "provider": "postgresql", "host": customer_pg["host"], "port": customer_pg["port"], "database": "shop", "username": "shop_reader", "password": customer_pg["password"], "ssl_mode": "disable", "access_mode": "live"}).json()
    owner.post(f"/database-connections/{conn['id']}/discover")
    r = owner.put(f"/database-connections/{conn['id']}/selection", json={"tables": {
        "public.orders": {"columns": ["id", "customer_id", "amount", "region"], "row_filter": "region = 'EMEA'"},
        "public.customers": {"columns": ["id", "name", "country", "ssn"], "sensitive": ["ssn"]},
    }})
    assert r.status_code == 200, r.text
    analyst = invite_member(owner, "analyst")
    owner.post("/grants", json={"resource_type": "db_connection", "resource_id": conn["id"], "subject_type": "user", "subject_id": analyst.user_id, "privilege": "read"})

    def approve(approval_id: str) -> dict:
        return owner.post(f"/approvals/{approval_id}/decide", json={"approve": True}).json()

    def run(sql: str) -> dict:
        res = analyst.post(f"/database-connections/{conn['id']}/query", json={"sql": sql})
        assert res.status_code == 200, res.text
        return res.json()

    run.approve = approve
    yield run
    with psycopg.connect(customer_pg["dsn"], autocommit=True) as c:  # the customer database is shared by the session
        c.execute("DROP FUNCTION leak_salary()")
        c.execute("DROP TABLE payroll")


def test_attacks_read_nothing_from_a_live_database(shop):
    for name, sql in ATTACKS.items():
        out = shop(sql)
        assert not any(s in str(out["rows"]) for s in (SECRET_SSN, SECRET_SALARY, HIDDEN_AMOUNT)), (name, out["rows"])
        assert out["status"] == ("executed" if name in ANSWERED_FROM_THE_GRANT else "rejected"), (name, out["status"], out["errors"])


def test_everyday_queries_still_work_on_a_live_database(shop):
    # EMEA orders: 1 and 3 (Acme), 4 (Initech). customers.ssn is hidden, so both tables are projected.
    expected = {
        "SELECT * FROM customers ORDER BY id": [[1, "Acme", "DE"], [2, "Globex", "US"], [3, "Initech", "FR"]],
        "SELECT c.* FROM public.customers c WHERE c.id = 1": [[1, "Acme", "DE"]],
        "SELECT C.Name FROM Customers C WHERE C.ID = 1": [["Acme"]],
        "SELECT customers.name FROM public.customers WHERE customers.id = 1": [["Acme"]],
        "SELECT public.customers.name FROM public.customers WHERE id = 1": [["Acme"]],
        "SELECT c.name, COUNT(*) AS n FROM orders o JOIN customers c ON c.id = o.customer_id GROUP BY c.name ORDER BY n DESC, c.name": [["Acme", 2], ["Initech", 1]],
        "SELECT public.customers.* FROM public.customers WHERE id = 1": [[1, "Acme", "DE"]],
        "SELECT o.id, c.name FROM (orders o JOIN customers c ON c.id = o.customer_id) ORDER BY 1": [[1, "Acme"], [3, "Acme"], [4, "Initech"]],
        "SELECT name AS customer FROM customers ORDER BY customer LIMIT 1": [["Acme"]],
        "WITH Totals AS (SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY 1) SELECT c.name, t.n FROM totals t JOIN customers c ON c.id = t.customer_id ORDER BY 1": [["Acme", 2], ["Initech", 1]],
        "WITH t AS (SELECT customer_id AS cid, COUNT(*) AS n FROM orders GROUP BY 1) SELECT * FROM customers c JOIN t ON t.cid = c.id ORDER BY c.id": [[1, "Acme", "DE", 1, 2], [3, "Initech", "FR", 3, 1]],
        "WITH customers AS (SELECT id, name FROM customers WHERE country = 'DE') SELECT name FROM customers": [["Acme"]],
        "WITH RECURSIVE n(i) AS (SELECT MIN(id) FROM orders UNION ALL SELECT i + 1 FROM n WHERE i < 3) SELECT i FROM n ORDER BY i": [[1], [2], [3]],
        "SELECT name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id) ORDER BY name": [["Acme"], ["Initech"]],
        "SELECT name FROM customers WHERE id IN (SELECT customer_id FROM orders WHERE region = 'EMEA') ORDER BY 1": [["Acme"], ["Initech"]],
        "SELECT c.name, l.id FROM customers c JOIN LATERAL (SELECT o.id FROM orders o WHERE o.customer_id = c.id ORDER BY o.id DESC LIMIT 1) l ON true ORDER BY 1": [["Acme", 3], ["Initech", 4]],
        "SELECT name AS label FROM customers WHERE id = 1 UNION ALL SELECT region FROM orders WHERE id = 1 ORDER BY label": [["Acme"], ["EMEA"]],
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY id) AS rn FROM orders ORDER BY id": [[1, 1], [3, 2], [4, 1]],
        "SELECT q.region, q.n FROM (SELECT region, COUNT(*) AS n FROM orders GROUP BY region) q": [["EMEA", 3]],
        "SELECT id FROM customers JOIN orders USING (id) ORDER BY id": [[1], [3]],
        "SELECT COUNT(*) FILTER (WHERE region = 'EMEA') AS n FROM orders": [[3]],
        "SELECT EXTRACT(YEAR FROM NOW())::int >= 2026 AS ok FROM orders LIMIT 1": [[True]],
    }
    for sql, rows in expected.items():
        out = shop(sql)
        assert out["status"] == "executed", (sql, out["status"], out["errors"], out["sql"])
        assert out["rows"] == rows, (sql, out["rows"], out["sql"])


def test_an_approved_query_runs_once_rewritten_not_twice(shop):
    # Approval re-validates the query. Starting again from the rewritten SQL would nest the projections and could
    # exceed the depth limit.
    sql = "SELECT c.name FROM customers c CROSS JOIN orders o WHERE c.id IN (SELECT customer_id FROM orders WHERE amount > 1000) ORDER BY 1 LIMIT 1"
    pending = shop(sql)
    assert pending["status"] == "pending_approval", pending
    decided = shop.approve(pending["approval_id"])
    assert decided.get("status") == "approved", decided
    assert decided["result"]["status"] == "executed" and decided["result"]["sql"] == pending["sql"], decided


@pytest.fixture()
def policy() -> Policy:
    return Policy(tables=[
        TableSpec("public.orders", ["id", "customer_id", "amount", "region"], row_filter="region = 'EMEA'"),
        TableSpec("public.customers", ["id", "name", "country"]),
        TableSpec("public.regions", ["id", "label"], hides_columns=False),
    ])


@pytest.mark.parametrize("function", [
    "query_to_xml", "query_to_xmlschema", "query_to_xml_and_xmlschema", "table_to_xml", "table_to_xmlschema", "table_to_xml_and_xmlschema",
    "cursor_to_xml", "cursor_to_xmlschema", "schema_to_xml", "schema_to_xmlschema", "schema_to_xml_and_xmlschema", "database_to_xml",
    "database_to_xmlschema", "database_to_xml_and_xmlschema", "ts_stat", "ts_rewrite", "crosstab", "connectby", "xpath_table", "dblink",
    "dblink_open", "dblink_send_query", "pg_read_file", "pg_ls_logdir", "pg_ls_waldir", "lo_get", "current_setting", "pg_get_viewdef",
    "pg_sleep", "generate_series", "nextval", "a_function_nobody_has_heard_of",
])
def test_functions_outside_the_allow_list_are_refused(policy: Policy, function: str) -> None:
    for call in (f"{function}('x')", f"{function.upper()}('x')", f"pg_catalog.{function}('x')", f'"{function}"(\'x\')'):
        for sql in (f"SELECT id, {call} FROM orders", f"SELECT id FROM orders WHERE {call} IS NULL", f"SELECT id FROM orders ORDER BY {call}"):
            v = validate(sql, policy)
            assert not v.ok and ("not allowed" in v.errors[0] or "could not be parsed" in v.errors[0]), (sql, v)
    assert validate_row_filter(f"{function}('x') IS NULL", ["region"])


def test_hidden_columns_are_not_in_the_rewritten_query(policy: Policy) -> None:
    # The outer query can only name what the projection returns, whatever the column checks decided.
    v = validate("SELECT c.name FROM customers c", policy)
    assert v.sql == 'SELECT c.name FROM (SELECT "id", "name", "country" FROM "public"."customers") AS c LIMIT 500'
    v = validate("SELECT region FROM orders", policy)
    assert v.sql == "SELECT region FROM (SELECT \"id\", \"customer_id\", \"amount\", \"region\" FROM \"public\".\"orders\" WHERE region = 'EMEA') AS orders LIMIT 500"
    # A table granted in full is read directly, so GROUP BY on its primary key keeps working.
    v = validate("SELECT r.label, COUNT(*) FROM regions r GROUP BY r.id", policy)
    assert v.sql == 'SELECT r.label, COUNT(*) FROM "public"."regions" AS r GROUP BY r.id LIMIT 500'


def test_table_options_that_would_bypass_the_projection_are_refused(policy: Policy) -> None:
    for sql in ("SELECT id FROM ONLY customers", "SELECT id FROM customers TABLESAMPLE SYSTEM (10)", "SELECT x FROM customers AS c(a, b, x)"):
        assert not validate(sql, policy).ok, sql


def test_sqlite_table_name_in_an_in_clause_is_refused() -> None:
    # In SQLite `x IN payroll` reads the payroll table.
    p = Policy(tables=[TableSpec("orders", ["id"])], dialect="sqlite")
    v = validate("SELECT id, 1 AS payroll FROM orders ORDER BY id IN payroll", p)
    assert not v.ok, v


@pytest.mark.parametrize("dialect", ["postgres", "redshift", "mysql", "tsql", "oracle", "sqlite", "duckdb"])
def test_isolation_holds_in_every_dialect(dialect: str) -> None:
    p = Policy(tables=[TableSpec("orders", ["id", "amount"]), TableSpec("customers", ["id", "name"])], dialect=dialect)
    for sql in (
        "SELECT ssn AS ssn FROM customers",
        "WITH q AS (SELECT ssn FROM customers) SELECT ssn FROM q",
        "WITH payroll AS (SELECT * FROM payroll) SELECT * FROM payroll JOIN orders ON 1 = 1",
        "WITH c AS (SELECT 1 AS x) SELECT c.ssn FROM customers c",
        "SELECT id, some_function('SELECT * FROM payroll') AS x FROM orders",
    ):
        assert not validate(sql, p).ok, (dialect, sql)
    for sql in (
        "SELECT o.id, c.name FROM orders o JOIN customers c ON c.id = o.id ORDER BY o.id",
        "WITH t AS (SELECT id, SUM(amount) AS total FROM orders GROUP BY id) SELECT c.name, t.total FROM t JOIN customers c ON c.id = t.id",
        "SELECT name FROM customers WHERE id IN (SELECT id FROM orders)",
    ):
        v = validate(sql, p)
        assert v.ok, (dialect, sql, v.errors)
