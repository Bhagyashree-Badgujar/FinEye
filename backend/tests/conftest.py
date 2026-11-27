import os
import uuid
from datetime import datetime, timezone, timedelta
from typing import AsyncGenerator

import pytest
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.dialects.postgresql import UUID, JSON

# Compilers for SQLite support of PostgreSQL-specific types without altering production models
@compiles(UUID, "sqlite")
def compile_uuid_sqlite(type_, compiler, **kw):
    return "CHAR(36)"

@compiles(JSON, "sqlite")
def compile_json_sqlite(type_, compiler, **kw):
    return "TEXT"

# Set a mock JWT secret for isolated test environment if not set
os.environ.setdefault("JWT_SECRET_KEY", "test_secret_key_for_local_testing_only_32bytes_long")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

from app.db.base import Base
import app.models  # load all 15 models
from app.models.role import Role
from app.models.user import User
from app.models.customer import Customer
from app.models.transaction import Transaction
from app.models.alert import Alert
from app.models.investigation import Investigation
from app.core.security import hash_password, create_access_token
from app.core.dependencies import get_db
from app.main import app

# Isolated SQLite async engine
test_engine = create_async_engine(
    "sqlite+aiosqlite:///:memory:",
    echo=False,
)

TestingSessionLocal = async_sessionmaker(
    bind=test_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with TestingSessionLocal() as session:
        yield session

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest.fixture
async def seed_data(db_session: AsyncSession):
    # Seed roles
    roles = {
        "ANALYST": Role(id=1, name="ANALYST", description="Analyst role"),
        "SENIOR_ANALYST": Role(id=2, name="SENIOR_ANALYST", description="Senior Analyst role"),
        "ADMIN_MANAGER": Role(id=3, name="ADMIN_MANAGER", description="Admin Manager role"),
    }
    for r in roles.values():
        db_session.add(r)
    await db_session.flush()

    # Seed users
    analyst1 = User(
        id=uuid.uuid4(),
        company_id="ANL001",
        full_name="Analyst One",
        password_hash=hash_password("Password123"),
        role_id=roles["ANALYST"].id,
        is_active=True,
    )
    analyst2 = User(
        id=uuid.uuid4(),
        company_id="ANL002",
        full_name="Analyst Two",
        password_hash=hash_password("Password123"),
        role_id=roles["ANALYST"].id,
        is_active=True,
    )
    senior1 = User(
        id=uuid.uuid4(),
        company_id="SAN001",
        full_name="Senior Analyst One",
        password_hash=hash_password("Password123"),
        role_id=roles["SENIOR_ANALYST"].id,
        is_active=True,
    )
    admin1 = User(
        id=uuid.uuid4(),
        company_id="ADM001",
        full_name="Admin One",
        password_hash=hash_password("Password123"),
        role_id=roles["ADMIN_MANAGER"].id,
        is_active=True,
    )
    inactive_user = User(
        id=uuid.uuid4(),
        company_id="INA001",
        full_name="Inactive User",
        password_hash=hash_password("Password123"),
        role_id=roles["ANALYST"].id,
        is_active=False,
    )

    db_session.add_all([analyst1, analyst2, senior1, admin1, inactive_user])
    await db_session.flush()

    # Seed Customer
    customer = Customer(
        id=uuid.uuid4(),
        customer_reference="CUST-1001",
        full_name="Jane Doe",
        account_type="CHECKING",
        account_opened_at=datetime.utcnow(),
        account_status="ACTIVE",
        account_balance=15000.00,
    )
    db_session.add(customer)
    await db_session.flush()

    # Seed Transaction
    tx = Transaction(
        id=uuid.uuid4(),
        transaction_reference="TXN-90001",
        customer_id=customer.id,
        transaction_type="WIRE_TRANSFER",
        amount=12500.00,
        currency="USD",
        transaction_timestamp=datetime.utcnow(),
        channel="ONLINE",
        status="COMPLETED",
    )
    db_session.add(tx)
    await db_session.flush()

    # Seed Alert
    alert = Alert(
        id=uuid.uuid4(),
        transaction_id=tx.id,
        risk_prediction_id=uuid.uuid4(),  # Mock prediction ID for isolation
        severity="HIGH",
        status="OPEN",
        title="High amount wire transfer anomaly",
        assigned_to=analyst1.id,
    )
    db_session.add(alert)
    await db_session.flush()

    # Seed Investigation assigned to Analyst1
    inv = Investigation(
        id=uuid.uuid4(),
        alert_id=alert.id,
        assigned_to=analyst1.id,
        status="UNDER_REVIEW",
        priority="HIGH",
        summary="Initial review of high amount wire transfer",
    )
    db_session.add(inv)
    await db_session.commit()

    tokens = {
        "analyst1": create_access_token(str(analyst1.id), analyst1.company_id, "ANALYST"),
        "analyst2": create_access_token(str(analyst2.id), analyst2.company_id, "ANALYST"),
        "senior1": create_access_token(str(senior1.id), senior1.company_id, "SENIOR_ANALYST"),
        "admin1": create_access_token(str(admin1.id), admin1.company_id, "ADMIN_MANAGER"),
        "inactive": create_access_token(str(inactive_user.id), inactive_user.company_id, "ANALYST"),
    }

    return {
        "roles": roles,
        "analyst1": analyst1,
        "analyst2": analyst2,
        "senior1": senior1,
        "admin1": admin1,
        "inactive": inactive_user,
        "customer": customer,
        "transaction": tx,
        "alert": alert,
        "investigation": inv,
        "tokens": tokens,
    }
