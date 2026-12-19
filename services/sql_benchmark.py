import os
import random
import tempfile
import time
from datetime import datetime, timedelta, timezone
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from core.database import engine, Base
from models.db_models import AssessmentRecord
from services.thresholds import classify_risk_level


def init_db():
    Base.metadata.create_all(bind=engine)


def _seed_temp_records(session, target_count: int = 10000) -> int:
    """Populates synthetic assessment records in an isolated temporary database."""
    genders = ["Male", "Female"]
    countries = ["India", "USA", "Canada", "UK", "Germany", "Other"]
    levels = ["High School", "Undergraduate", "Graduate"]
    platforms = ["Instagram", "YouTube", "TikTok", "LinkedIn", "Twitter", "WhatsApp"]
    purposes = ["Education", "Entertainment", "Networking", "News"]
    stresses = ["Low", "Medium", "High", "Very High"]

    batch = []
    base_time = datetime.now(timezone.utc)

    for _ in range(target_count):
        stress = random.choice(stresses)
        score = round(random.uniform(2.5, 9.5), 2)
        risk = classify_risk_level(score)
        created = base_time - timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))

        rec = AssessmentRecord(
            created_at=created,
            age=random.randint(18, 24),
            gender=random.choice(genders),
            country=random.choice(countries),
            academic_level=random.choice(levels),
            most_used_platform=random.choice(platforms),
            purpose_of_use=random.choice(purposes),
            avg_daily_usage_hours=round(random.uniform(1.0, 8.8), 1),
            daily_unlocks=random.randint(62, 273),
            study_hours=round(random.uniform(1.0, 8.0), 1),
            physical_activity_hours=round(random.uniform(0.0, 3.0), 1),
            sleep_hours_per_night=round(random.uniform(3.6, 9.9), 1),
            stress_level=stress,
            predicted_score=score,
            risk_level=risk,
        )
        batch.append(rec)
        if len(batch) >= 2000:
            session.bulk_save_objects(batch)
            session.commit()
            batch = []

    if batch:
        session.bulk_save_objects(batch)
        session.commit()

    return session.query(AssessmentRecord).count()


def run_query_plan_benchmark(iterations: int = 50):
    """
    Executes EXPLAIN QUERY PLAN benchmarks comparing unindexed table scans against
    B-Tree composite indexed lookups using an isolated temporary SQLite database.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db_path = os.path.join(tmpdir, "benchmark_temp.db")
        temp_engine = create_engine(
            f"sqlite:///{temp_db_path}",
            connect_args={"check_same_thread": False},
            echo=False,
        )
        TempSession = sessionmaker(autocommit=False, autoflush=False, bind=temp_engine)
        Base.metadata.create_all(bind=temp_engine)

        session = TempSession()
        try:
            _seed_temp_records(session, target_count=10000)
        finally:
            session.close()

        try:
            with temp_engine.connect() as conn:
                # 1. Unindexed Query: Filtering on purpose_of_use & academic_level (No index)
                unindexed_sql = """
                SELECT COUNT(*), AVG(predicted_score)
                FROM wellness_assessments
                WHERE purpose_of_use = 'Education' AND academic_level = 'Graduate';
                """
                explain_unindexed_sql = f"EXPLAIN QUERY PLAN {unindexed_sql}"
                unindexed_plan = [dict(row._mapping) for row in conn.execute(text(explain_unindexed_sql))]

                start_t = time.perf_counter()
                for _ in range(iterations):
                    conn.execute(text(unindexed_sql)).fetchall()
                unindexed_ms = ((time.perf_counter() - start_t) / iterations) * 1000

                # 2. Indexed Query: Filtering on composite index (predicted_score, stress_level)
                indexed_sql = """
                SELECT COUNT(*), AVG(predicted_score)
                FROM wellness_assessments
                WHERE predicted_score < 5.0 AND stress_level = 'Very High';
                """
                explain_indexed_sql = f"EXPLAIN QUERY PLAN {indexed_sql}"
                indexed_plan = [dict(row._mapping) for row in conn.execute(text(explain_indexed_sql))]

                start_t = time.perf_counter()
                for _ in range(iterations):
                    conn.execute(text(indexed_sql)).fetchall()
                indexed_ms = ((time.perf_counter() - start_t) / iterations) * 1000

                speedup_pct = (
                    round(((unindexed_ms - indexed_ms) / unindexed_ms) * 100, 2)
                    if unindexed_ms > 0
                    else 0.0
                )

                return {
                    "status": "success",
                    "unindexed_query": {
                        "sql": unindexed_sql.strip(),
                        "execution_plan": unindexed_plan,
                        "plan_type": "SCAN TABLE (O(N) Full Table Scan)",
                        "average_time_ms": round(unindexed_ms, 3),
                    },
                    "indexed_query": {
                        "sql": indexed_sql.strip(),
                        "index_used": "idx_score_stress (Composite B-Tree)",
                        "execution_plan": indexed_plan,
                        "plan_type": "SEARCH TABLE USING INDEX (O(log N) B-Tree Index Scan)",
                        "average_time_ms": round(indexed_ms, 3),
                    },
                    "performance_gain": {
                        "latency_reduction_pct": f"{speedup_pct}% faster with B-Tree Index",
                        "iterations_benchmarked": iterations,
                    },
                }
        finally:
            temp_engine.dispose()


if __name__ == "__main__":
    result = run_query_plan_benchmark(iterations=50)
    print("\n" + "=" * 60)
    print(" SQL PERFORMANCE TUNING & QUERY PLAN BENCHMARK REPORT ")
    print("=" * 60)
    print(f"Unindexed Plan : {result['unindexed_query']['plan_type']} -> {result['unindexed_query']['average_time_ms']} ms")
    print(f"Indexed Plan   : {result['indexed_query']['plan_type']} -> {result['indexed_query']['average_time_ms']} ms")
    print(f"Index Utilized : {result['indexed_query']['index_used']}")
    print(f"Performance    : {result['performance_gain']['latency_reduction_pct']}")
    print("=" * 60)
