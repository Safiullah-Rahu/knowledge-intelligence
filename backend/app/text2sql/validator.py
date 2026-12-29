"""SQL safety validator and rewriter.

Never executes anything. Given SQL (typically LLM-generated) and a policy
derived from the connection's table selection and the requesting user's
grants, it either rejects the query or returns a rewritten, safe query:

* exactly one statement, read-only (SELECT / set operations / CTEs);
* no DDL/DML/session/transaction/admin commands anywhere in the tree;
* only allow-listed functions: anything unknown is refused, because a function
  can run SQL it receives as a string (``query_to_xml``) or read files;
* only allow-listed tables, only allowed (non-sensitive) columns, with CTEs,
  aliases and columns resolved in their own query scope;
* every granted table with hidden columns or an admin row filter replaced by a
  subquery that returns only the allowed columns and rows, so data outside the
  grant is not there to be read whatever the rest of the query says;
* ``SELECT *`` expanded to the allowed columns;
* a hard row ``LIMIT``; join-count limit; cross joins and sensitive tables
  routed to human approval.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import ParseError

_FORBIDDEN_NODES = tuple(
    getattr(exp, n)
    for n in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "Merge", "TruncateTable", "Command", "Into",
        "Set", "Pragma", "Use", "Copy", "Transaction", "Commit", "Rollback", "Grant", "LoadData", "Describe", "Show",
        "Attach", "Detach", "Install", "Kill", "Analyze", "Export", "Lock", "Cache", "Uncache", "Refresh",
        # OPERATOR(schema.op) can name a user-defined operator; parameters and variables have no value here.
        "Operator", "Parameter", "SessionParameter", "Placeholder",
    )
    if hasattr(exp, n)
)

# The functions a query may call, as sqlglot names them (typed functions) or as written (all others). This is an
# allow-list on purpose. A deny-list missed query_to_xml(), which runs any SQL passed to it as a string, and can never
# know about user-defined functions. Before adding a name, check that the function cannot run SQL, name a table, or
# read a file, a setting or a sequence, in any supported database.
_FUNCTION_NAMES = """
    and or xor not case if iff ifnull isnull nvl nvl2 coalesce nullif greatest least exists cast try_cast convert collate
    decode_case choose field num_nonnulls num_nulls

    count count_if sum avg total min max median mode quantile quantile_cont quantile_disc approx_quantile approx_distinct
    percentile_cont percentile_disc stddev stddev_pop stddev_samp variance variance_pop var var_samp var_pop corr covar_pop
    covar_samp regr_avgx regr_avgy regr_count regr_intercept regr_r2 regr_slope regr_sxx regr_sxy regr_syy skewness
    kurtosis logical_and logical_or every any_value arg_max arg_min first last array_agg array_unique_agg group_concat
    string_agg listagg histogram product entropy fsum favg grouping grouping_id
    row_number rank dense_rank percent_rank cume_dist ntile lag lead first_value last_value nth_value

    abs ceil ceiling floor round trunc truncate mod sign sqrt cbrt pow power exp ln log log2 log10 pi degrees radians
    sin cos tan cot asin acos atan atan2 sinh cosh tanh safe_divide width_bucket rand random is_nan is_inf isnumeric
    isfinite gcd lcm bit_count

    lower upper initcap trim ltrim rtrim btrim length len char_length character_length octet_length byte_length concat
    concat_ws substr substring substring_index left right pad lpad rpad replace overlay reverse translate split
    split_part string_to_array array_to_string starts_with ends_with contains str_position position instr strpos
    charindex patindex locate find_in_set stuff similarity hex ascii chr char unicode md5 format printf to_char to_number number_to_str
    regexp_like regexp_i_like regexp_full_match regexp_match regexp_matches regexp_replace regexp_extract regexp_extract_all regexp_substr
    regexp_substr_all regexp_instr regexp_count regexp_split levenshtein soundex

    now today clock_timestamp statement_timestamp transaction_timestamp timezone convert_timezone
    date time datetime timestamp current_date current_time current_timestamp current_datetime localtime localtimestamp
    systimestamp getdate sysdatetime utc_date utc_time utc_timestamp extract date_part datepart datename date_trunc
    timestamp_trunc datetime_trunc time_trunc date_bin date_add date_sub date_diff datediff dateadd timestampdiff
    timestampadd datetime_add datetime_sub datetime_diff timestamp_add timestamp_sub timestamp_diff time_add time_sub
    time_diff ts_or_ds_add ts_or_ds_diff ts_or_ds_to_date ts_or_ds_to_date_str ts_or_ds_to_datetime ts_or_ds_to_timestamp
    ts_or_ds_to_time add_months months_between age last_day eomonth make_date make_time make_timestamp make_timestamptz
    make_interval date_from_parts time_from_parts timestamp_from_parts to_date to_timestamp to_days str_to_date
    str_to_time str_to_unix time_to_str time_to_unix time_str_to_time time_str_to_date time_str_to_unix unix_to_time
    unix_to_str unix_to_time_str date_format strftime strptime try_strptime makedate period_diff julianday unixepoch from_unixtime unix_timestamp epoch
    epoch_ms justify_days justify_hours justify_interval year quarter month week week_of_year weekofyear yearweek weekday day dayofmonth
    day_of_month dayofweek day_of_week dayofweek_iso dayofyear day_of_year hour minute second millisecond microsecond
    dayname monthname isodow isoyear year_of_week year_of_week_iso

    json_extract json_extract_scalar jsonb_extract jsonb_extract_scalar json_extract_path json_extract_path_text
    jsonb_extract_path jsonb_extract_path_text json_extract_string json_value json_type json_typeof jsonb_typeof
    json_array_length jsonb_array_length jsonb_contains j_s_o_n_b_contains_top_key json_unquote
    to_json to_jsonb json_agg jsonb_agg j_s_o_n_array_agg json_build_object jsonb_build_object
    array array_size array_length cardinality list_contains array_contains array_contains_all array_contained_by array_overlaps
    array_position array_first array_last unnest explode typeof
"""
_ALLOWED_FUNCTIONS = frozenset(_FUNCTION_NAMES.split())

# Databases where a select alias can be used in the rest of the query (WHERE, later select items), not only in
# GROUP BY and ORDER BY.
_LATERAL_ALIAS_DIALECTS = {"duckdb", "redshift", "sqlite", "snowflake", "databricks"}


@dataclass
class TableSpec:
    name: str                                  # as referenced in SQL, e.g. "public.orders" or "orders"
    columns: list[str]                         # allowed (non-sensitive, non-excluded) columns
    row_filter: str | None = None              # SQL boolean expression over this table's columns
    requires_approval: bool = False
    hides_columns: bool = True                 # False only when `columns` is the whole table

    @property
    def bare(self) -> str:
        return self.name.split(".")[-1].lower()

    def allows(self, column: str) -> bool:
        return column.lower() in {c.lower() for c in self.columns}


@dataclass
class Policy:
    tables: list[TableSpec]
    dialect: str = "postgres"
    max_rows: int = 500
    max_joins: int = 4
    max_subquery_depth: int = 3
    require_approval_for_cross_join: bool = True

    def lookup(self, table: exp.Table) -> TableSpec | None:
        parts = [p for p in (table.catalog, table.db, table.name) if p]
        full = ".".join(parts).lower()
        for spec in self.tables:
            if spec.name.lower() == full:
                return spec
        bare = table.name.lower()
        matches = [s for s in self.tables if s.bare == bare and ("." not in full)]
        return matches[0] if len(matches) == 1 else None


@dataclass
class Validation:
    ok: bool
    sql: str = ""
    errors: list[str] = field(default_factory=list)
    needs_approval: bool = False
    approval_reasons: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


def _reject(*errors: str) -> Validation:
    return Validation(ok=False, errors=list(errors))


# --------------------------------------------------------------------- functions


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, (exp.Anonymous, exp.AnonymousAggFunc)):
        return str(node.this).lower()  # a quoted name keeps its quotes, so it never matches the allow-list
    return node.sql_name().lower()


def _function_problem(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
        return "Schema-qualified functions are not allowed."
    if isinstance(node, exp.Func) and _function_name(node) not in _ALLOWED_FUNCTIONS:
        return f"Function '{_function_name(node)}' is not allowed."
    return None


# ------------------------------------------------------------------------- names


def _arg(node: exp.Expression, name: str) -> exp.Expression | None:
    """``from`` and ``with`` arguments, whose keys gained an underscore in newer sqlglot versions."""
    return node.args.get(f"{name}_") or node.args.get(name)


class _Scopes:
    """Which table, CTE or alias a name refers to, following SQL's scoping rules.

    Names are compared as the database compares them: unquoted PostgreSQL names fold to lower case, so ``"Orders"`` and
    ``orders`` are two different things there and the same thing in SQLite.
    """

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self._dialect = Dialect.get_or_raise(policy.dialect)

    def key(self, identifier: exp.Expression) -> str:
        if not isinstance(identifier, exp.Identifier):
            return str(identifier)
        return self._dialect.normalize_identifier(identifier.copy()).name

    def cte(self, table: exp.Table) -> exp.CTE | None:
        """The CTE a table reference reads, or None when it names a real table.

        A CTE sees the ones before it, and itself only under WITH RECURSIVE: in
        ``WITH payroll AS (SELECT * FROM payroll) ...`` the inner name is the real table.
        """
        if table.db or not isinstance(table.this, exp.Identifier):
            return None
        wanted = self.key(table.this)
        inside: exp.Expression | None = None
        node: exp.Expression | None = table
        while node is not None:
            if isinstance(node, exp.CTE):
                inside = node
            with_ = _arg(node, "with")
            if with_ is not None:
                visible = list(with_.expressions)
                position = next((i for i, c in enumerate(visible) if c is inside), None)
                if position is not None:
                    visible = visible[: position + bool(with_.args.get("recursive"))]
                for cte in reversed(visible):
                    if self.key(cte.args["alias"].this) == wanted:
                        return cte
            node = node.parent
        return None

    def sources(self, select: exp.Select) -> dict[str, TableSpec | exp.Expression]:
        """What a SELECT reads directly, by alias: the policy entry of a table, or the CTE / derived table itself."""
        out: dict[str, TableSpec | exp.Expression] = {}
        for n, item in enumerate(_from_items(select)):
            alias = item.args.get("alias")
            name = alias.this if isinstance(alias, exp.TableAlias) and alias.this is not None else item.this if isinstance(item, exp.Table) else None
            source: TableSpec | exp.Expression | None = item
            if isinstance(item, exp.Table):
                source = self.cte(item) or self.policy.lookup(item)
            if source is not None:
                out[self.key(name) if name is not None else f"\0{n}"] = source
        return out


def _from_items(select: exp.Select) -> Iterator[exp.Expression]:
    """Tables and derived tables in a SELECT's FROM clause, including those in parenthesised joins."""
    from_ = _arg(select, "from")
    stack = ([from_.this] if from_ is not None else []) + [j.this for j in select.args.get("joins") or []] + list(select.args.get("laterals") or [])
    while stack:
        item = stack.pop(0)
        yield item
        stack += [j.this for j in item.args.get("joins") or []]
        if isinstance(item, exp.Subquery) and isinstance(item.this, (exp.Table, exp.Subquery)):
            stack.append(item.this)


def _enclosing(node: exp.Expression, *kinds: type[exp.Expression]) -> exp.Expression | None:
    cur = node.parent
    while cur is not None and not isinstance(cur, kinds):
        cur = cur.parent
    return cur


def _visible_selects(node: exp.Expression) -> Iterator[exp.Select]:
    """The SELECTs whose tables a name can refer to, innermost first.

    A subquery sees the queries around it, but a CTE does not see the query it belongs to, and a derived table does not
    see its neighbours in FROM unless it is LATERAL.
    """
    nested = in_from = lateral = False
    child = node
    while child.parent is not None:
        parent = child.parent
        lateral = lateral or isinstance(child, exp.Lateral)
        in_from = in_from or (isinstance(parent, (exp.From, exp.Join)) and child.arg_key == "this")
        if isinstance(parent, exp.Select):
            if not nested or not (isinstance(child, exp.With) or (in_from and not lateral)):
                yield parent
            nested, in_from, lateral = True, False, False
        child = parent


def _output_names(source: exp.Expression) -> set[str] | None:
    """Column names a CTE or derived table returns, or None when they are not known from the text."""
    alias = source.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.columns:
        return {c.name.lower() for c in alias.columns}
    query = source.this
    while isinstance(query, exp.Subquery):
        query = query.this
    if not isinstance(query, exp.Query):
        return None
    names = {n.lower() for n in query.named_selects}
    return None if "*" in names or "" in names else names


def _provides(source: TableSpec | exp.Expression, column: str) -> bool:
    if isinstance(source, TableSpec):
        return source.allows(column)
    names = _output_names(source)
    return names is None or column.lower() in names


def _is_alias_reference(name: str, col: exp.Expression, query: exp.Expression, dialect: str) -> bool:
    """True when an unqualified name can refer to an alias of its own SELECT list.

    Never inside the alias's own expression: in ``SELECT ssn AS ssn`` the first name is the column.
    """
    if isinstance(query, exp.SetOperation):
        return name in {n.lower() for n in query.named_selects}
    position, node = None, col
    while node.parent is not query:
        node = node.parent
    for i, item in enumerate(query.expressions):
        if item is node:
            position = i
    if position is None and node.arg_key not in ("order", "group", "having", "qualify") and dialect not in _LATERAL_ALIAS_DIALECTS:
        return False
    if position is not None and dialect not in _LATERAL_ALIAS_DIALECTS:
        return False
    return name in {e.alias.lower() for e in query.expressions[:position] if isinstance(e, exp.Alias)}


def _name_problem(name: str, node: exp.Expression, scopes: _Scopes) -> str | None:
    """Check an unqualified column name against the queries around it, innermost first."""
    query = _enclosing(node, exp.Select, exp.SetOperation)
    if query is None:  # ORDER BY on a parenthesised query
        outer = _enclosing(node, exp.Subquery)
        return None if outer is not None and _provides(outer, name) else f"Column '{name}' is not available."
    if _is_alias_reference(name.lower(), node, query, scopes.policy.dialect):
        return None
    if any(_provides(s, name) for select in _visible_selects(node) for s in scopes.sources(select).values()):
        return None
    return f"Column '{name}' is not available."


def _column_problem(col: exp.Column, scopes: _Scopes) -> str | None:
    if isinstance(col.this, exp.Star):
        # t.* is expanded below as a select item; inside a function it would be the whole row.
        return None if isinstance(col.parent, exp.Select) and col.arg_key == "expressions" else "A whole row (t.*) can only be a select item."
    if not col.args.get("table"):
        return _name_problem(col.name, col, scopes)
    parts = col.parts
    for select in _visible_selects(col):
        sources = scopes.sources(select)
        for i in range(len(parts) - 1, 0, -1):  # alias.column, schema.table.column, or alias.struct_column.field
            source = sources.get(scopes.key(parts[i - 1]))
            if source is not None:
                return None if _provides(source, parts[i].name) else f"Column '{parts[i - 1].name}.{parts[i].name}' is not available."
    if len(parts) == 2 and _name_problem(parts[0].name, col, scopes) is None:
        return None  # a field of an allowed struct column
    return f"'{parts[-2].name}' is not a table in this query."


# --------------------------------------------------------------------- structure


def _single_row(query: exp.Expression, scopes: _Scopes, seen: tuple[exp.Expression, ...]) -> bool:
    """True when a query returns at most one row: a constant SELECT, an aggregate without GROUP BY, LIMIT 1, or a
    SELECT without joins over another such source (a date window in a CTE, for example)."""
    if not isinstance(query, exp.Select) or query.args.get("joins") or query.args.get("group"):
        return False
    limit = query.args.get("limit")
    if limit is not None and isinstance(limit.expression, exp.Literal) and limit.expression.this == "1":
        return True
    if query.expressions and all(isinstance(e.unalias(), exp.AggFunc) for e in query.expressions):
        return True
    source = _arg(query, "from")
    return source is None or _single_row_source(source.this, scopes, seen)


def _single_row_source(node: exp.Expression, scopes: _Scopes, seen: tuple[exp.Expression, ...] = ()) -> bool:
    if isinstance(node, exp.Subquery):
        return _single_row(node.this, scopes, seen)
    cte = scopes.cte(node) if isinstance(node, exp.Table) else None
    return cte is not None and not any(cte is s for s in seen) and _single_row(cte.this, scopes, (*seen, cte))


def _depth(node: exp.Expression) -> int:
    depth, cur = 0, node.parent
    while cur is not None:
        if isinstance(cur, (exp.Subquery, exp.Select)) and cur is not node:
            depth += 1
        cur = cur.parent
    return depth


# ----------------------------------------------------------------------- rewrite


def _exact(name: str, dialect: str) -> exp.Identifier:
    """A discovered name, quoted. Oracle reports its case-insensitive names in lower case; quoting would change those."""
    return exp.to_identifier(name, quoted=not (dialect == "oracle" and name == name.lower()))


def _real_table(spec: TableSpec, dialect: str) -> exp.Table:
    schema, _, name = spec.name.rpartition(".")
    return exp.Table(this=_exact(name, dialect), db=_exact(schema, dialect) if schema else None)


def _expand_stars(select: exp.Select, scopes: _Scopes) -> None:
    """Replace ``*`` and ``t.*`` over granted tables with their allowed columns."""
    merged = any(j.args.get("using") or j.args.get("method") for j in select.args.get("joins") or [])
    sources = scopes.sources(select)
    expressions: list[exp.Expression] = []
    for e in select.expressions:
        qualified = isinstance(e, exp.Column) and isinstance(e.this, exp.Star)
        if not qualified and not isinstance(e, exp.Star):
            expressions.append(e)
            continue
        wanted = {k: s for k, s in sources.items() if not qualified or k == scopes.key(e.args["table"])}
        # Left as written: SELECT * EXCLUDE (...), unnamed derived tables, and USING joins, which merge columns. The
        # projected tables below return only allowed columns there too.
        star = e.this if qualified else e
        if any(star.args.values()) or not wanted or any(k.startswith("\0") for k in wanted) or (merged and not qualified):
            expressions.append(e)
            continue
        for key, source in wanted.items():
            table = exp.to_identifier(key, quoted=True) if len(sources) > 1 or qualified else None
            if isinstance(source, TableSpec):
                expressions += [exp.Column(this=_exact(c, scopes.policy.dialect), table=table.copy() if table else None) for c in source.columns]
            else:
                expressions.append(exp.Column(this=exp.Star(), table=table) if table else exp.Star())
    select.set("expressions", expressions)


def _restrict(table: exp.Table, spec: TableSpec, dialect: str) -> str | None:
    """Swap a granted table for a subquery with only its allowed columns and rows. Returns a problem, or None."""
    alias = table.args.get("alias")
    if {k for k, v in table.args.items() if v} - {"this", "db", "catalog", "alias", "joins"} or (alias is not None and alias.args.get("columns")):
        return f"Table options (TABLESAMPLE, ONLY, PIVOT, renamed columns) are not supported on '{spec.name}'."
    name = (alias.this if alias is not None and alias.this is not None else table.this).copy()
    real = _real_table(spec, dialect)
    if spec.hides_columns or spec.row_filter:
        query = exp.select(*(exp.Column(this=_exact(c, dialect)) for c in spec.columns)).from_(real)
        if spec.row_filter:
            try:
                query = query.where(sqlglot.parse_one(spec.row_filter, read=dialect, into=exp.Condition))
            except ParseError:
                return f"Row filter for {spec.name} is invalid; contact an administrator."
        replacement: exp.Expression = query.subquery()
    else:
        replacement = real
    replacement.set("alias", exp.TableAlias(this=name))
    if table.args.get("joins"):
        replacement.set("joins", table.args["joins"])
    table.replace(replacement)
    return None


def validate(sql: str, policy: Policy) -> Validation:
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        return _reject("Empty query.")
    if len(sql) > 20_000:
        return _reject("Query is too long.")
    try:
        statements = [s for s in sqlglot.parse(sql, read=policy.dialect) if s is not None]
    except ParseError as exc:
        return _reject(f"SQL could not be parsed: {str(exc).splitlines()[0][:200]}")
    if len(statements) != 1:
        return _reject("Exactly one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        return _reject(f"Only read-only SELECT queries are allowed (got {type(tree).__name__.upper()}).")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return _reject(f"Forbidden operation: {type(node).__name__.upper()}.")
        problem = _function_problem(node)
        if problem:
            return _reject(problem)
        if isinstance(node, exp.Table) and not isinstance(node.this, exp.Identifier):
            return _reject("Table functions and file readers are not allowed.")
        if isinstance(node, exp.In) and node.args.get("field") is not None:
            return _reject("Use IN with a list or a subquery.")  # SQLite reads a whole table in `x IN some_table`
    scopes = _Scopes(policy)
    errors: list[str] = []
    approval: list[str] = []
    granted: list[tuple[exp.Table, TableSpec]] = []
    for table in tree.find_all(exp.Table):
        if scopes.cte(table) is not None:
            continue
        spec = policy.lookup(table)
        if spec is None:
            errors.append(f"Table '{table.sql(dialect=policy.dialect)}' is not available.")
            continue
        granted.append((table, spec))
        if spec.requires_approval:
            approval.append(f"Table {spec.name} requires approval.")
        if _depth(table) > policy.max_subquery_depth + 1:
            errors.append("Query nesting is too deep.")
    if errors:
        return Validation(ok=False, errors=sorted(set(errors)))
    if not granted:
        return _reject("The query does not read any allowed table.")
    # Columns: every reference must resolve to an allowed column in its own scope.
    joins = list(tree.find_all(exp.Join))
    errors = [p for col in tree.find_all(exp.Column) if (p := _column_problem(col, scopes))]
    errors += [p for j in joins for name in j.args.get("using") or [] if (p := _name_problem(name.name, j, scopes))]
    if errors:
        return Validation(ok=False, errors=sorted(set(errors)))
    # Joins.
    if len(joins) > policy.max_joins:
        return _reject(f"Too many joins ({len(joins)} > {policy.max_joins}).")
    for j in joins:
        # A cross join against a one-row source (a date window, a total) cannot multiply rows, so it needs no approval.
        if not j.args.get("on") and not j.args.get("using") and policy.require_approval_for_cross_join and not _single_row_source(j.this, scopes):
            approval.append("Cross join (no join condition) requires approval.")
    for col in tree.find_all(exp.Column):
        # schema.table.column does not resolve once the table is a subquery; table.column does.
        if col.args.get("db") and any(scopes.key(col.args["table"]) in scopes.sources(select) for select in _visible_selects(col)):
            col.set("db", None)
            col.set("catalog", None)
    for select in list(tree.find_all(exp.Select)):
        _expand_stars(select, scopes)
    for table, spec in granted:
        problem = _restrict(table, spec, policy.dialect)
        if problem:
            return _reject(problem)
    # Enforce the row limit on the outermost query.
    limit_node = tree.args.get("limit")
    if isinstance(tree, exp.Select):
        current = None
        if limit_node is not None and isinstance(limit_node.expression, exp.Literal) and limit_node.expression.is_int:
            current = int(limit_node.expression.this)
        if current is None or current > policy.max_rows:
            tree = tree.limit(policy.max_rows)
    else:
        tree = exp.select("*").from_(tree.subquery(alias="q")).limit(policy.max_rows)
    out = tree.sql(dialect=policy.dialect, comments=False)
    return Validation(ok=True, sql=out, needs_approval=bool(approval), approval_reasons=sorted(set(approval)), tables=sorted({s.name for _, s in granted}))


def validate_row_filter(expression: str, columns: list[str], dialect: str = "postgres") -> list[str]:
    """Admin-side check for row-filter expressions."""
    try:
        cond = sqlglot.parse_one(expression, read=dialect, into=exp.Condition)
    except ParseError as exc:
        return [f"Invalid filter: {str(exc).splitlines()[0][:200]}"]
    problems = []
    allowed = {c.lower() for c in columns}
    for node in cond.walk():
        if isinstance(node, (exp.Select, exp.Subquery)) or isinstance(node, _FORBIDDEN_NODES):
            problems.append("Filters cannot contain subqueries or statements.")
        problem = _function_problem(node)
        if problem:
            problems.append(problem.replace(" is not allowed.", " is not allowed in filters."))
        if isinstance(node, exp.Column) and node.name.lower() not in allowed:
            problems.append(f"Unknown column '{node.name}' in filter.")
    return sorted(set(problems))
