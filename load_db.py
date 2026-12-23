"""Step 4: load the quarterly table and company list into DuckDB.

DuckDB is a single-file analytics database (like SQLite, built for
aggregations). The SQL tool and the app's SQL console query it.
"""
import duckdb

from config import COMPANIES_CSV, DUCKDB_PATH, QUARTERS_CSV


def main():
    con = duckdb.connect(str(DUCKDB_PATH))
    con.execute(f"CREATE OR REPLACE TABLE companies AS SELECT * FROM read_csv_auto('{COMPANIES_CSV}', types={{'cik': 'VARCHAR'}})")
    con.execute(f"CREATE OR REPLACE TABLE quarters AS SELECT * FROM read_csv_auto('{QUARTERS_CSV}', types={{'period_start': 'DATE', 'period_end': 'DATE'}})")
    # Trailing-twelve-month view: the sum of the last 4 quarters at each point.
    con.execute("""
        CREATE OR REPLACE VIEW ttm AS
        SELECT ticker, label, period_end,
               sum(revenue)          OVER w AS revenue_ttm,
               sum(net_income)       OVER w AS net_income_ttm,
               sum(operating_income) OVER w AS operating_income_ttm,
               sum(free_cash_flow)   OVER w AS free_cash_flow_ttm,
               count(revenue)        OVER w AS quarters_in_window
        FROM quarters
        WINDOW w AS (PARTITION BY ticker ORDER BY period_end ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
    """)
    for t in ("companies", "quarters", "ttm"):
        print(f"{t:<10} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>6} rows")
    print(con.execute("""
        SELECT ticker, label, round(revenue_ttm/1e9,1) AS rev_ttm_b
        FROM ttm QUALIFY row_number() OVER (PARTITION BY ticker ORDER BY period_end DESC) = 1
        ORDER BY revenue_ttm DESC LIMIT 6""").df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
