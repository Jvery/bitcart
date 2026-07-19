from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from dishka import Scope
from fastapi import FastAPI
from sqlalchemy import text

from api.db import AsyncSession
from api.invoices import InvoiceStatus
from api.services.crud.invoices import InvoiceService
from api.services.payment_processor import PaymentProcessor
from api.services.plugin_registry import PluginRegistry
from tests.helper import create_invoice

if TYPE_CHECKING:
    from httpx import AsyncClient as TestClient

pytestmark = pytest.mark.anyio


async def get_backend_pid(session: AsyncSession) -> int:
    return int(await session.scalar(text("SELECT pg_backend_pid()")))


async def wait_until_blocked(
    observer: AsyncSession,
    *,
    blocked_pid: int,
    blocker_pid: int,
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + 10
    while asyncio.get_running_loop().time() < deadline:
        row = (
            (
                await observer.execute(
                    text(
                        "SELECT pg_blocking_pids(:blocked_pid) AS blocking_pids, "
                        "wait_event_type, wait_event, query "
                        "FROM pg_stat_activity WHERE pid = :blocked_pid"
                    ),
                    {"blocked_pid": blocked_pid},
                )
            )
            .mappings()
            .one()
        )
        if blocker_pid in row["blocking_pids"] and row["wait_event_type"] == "Lock":
            return dict(row)
        await asyncio.sleep(0.05)
    raise TimeoutError(f"backend {blocked_pid} did not block on {blocker_pid}")


def assert_no_expired_effects(
    publish: AsyncMock,
    send_ipn: AsyncMock,
    run_hook: AsyncMock,
) -> None:
    assert all(call.args[-1].get("status") != InvoiceStatus.EXPIRED for call in publish.await_args_list)
    assert all(call.args[-1] != InvoiceStatus.EXPIRED for call in send_ipn.await_args_list)
    assert all(call.args[0] != "invoice_expired" for call in run_hook.await_args_list)


async def test_expiry_cannot_overwrite_concurrent_paid_invoice(
    app: FastAPI,
    client: TestClient,
    token: str,
    mocker: pytest_mock.MockerFixture,
) -> None:
    invoice_data = await create_invoice(client, token)
    payment_processor = await app.state.dishka_container.get(PaymentProcessor)
    plugin_registry = await app.state.dishka_container.get(PluginRegistry)
    publish = mocker.patch("api.utils.redis.publish_message", new_callable=AsyncMock)
    send_ipn = mocker.patch("api.services.ipn_sender.IPNSender.send_invoice_ipn", new_callable=AsyncMock)
    run_hook = mocker.spy(plugin_registry, "run_hook")

    async with app.state.dishka_container(scope=Scope.REQUEST) as payment_container:
        payment_session = await payment_container.get(AsyncSession)
        payment_service = await payment_container.get(InvoiceService)
        invoice = await payment_service.get(invoice_data["id"], atomic_update=True)
        invoice.update(status=InvoiceStatus.PAID)
        await payment_session.flush()
        payment_pid = await get_backend_pid(payment_session)

        async with app.state.dishka_container(scope=Scope.REQUEST) as expiry_container:
            expiry_session = await expiry_container.get(AsyncSession)
            expiry_pid = await get_backend_pid(expiry_session)
            expiry_task = asyncio.create_task(payment_processor.process_expire_task(invoice, di_context=expiry_container))
            async with app.state.dishka_container(scope=Scope.REQUEST) as observer_container:
                observer = await observer_container.get(AsyncSession)
                await wait_until_blocked(observer, blocked_pid=expiry_pid, blocker_pid=payment_pid)
            await payment_session.commit()
            await asyncio.wait_for(expiry_task, timeout=10)

    async with app.state.dishka_container(scope=Scope.REQUEST) as verify_container:
        service = await verify_container.get(InvoiceService)
        final_invoice = await service.get(invoice_data["id"])
    assert final_invoice.status == InvoiceStatus.PAID
    assert_no_expired_effects(publish, send_ipn, run_hook)


async def test_pending_invoice_expires_once(
    app: FastAPI,
    client: TestClient,
    token: str,
    mocker: pytest_mock.MockerFixture,
) -> None:
    invoice_data = await create_invoice(client, token)
    payment_processor = await app.state.dishka_container.get(PaymentProcessor)
    plugin_registry = await app.state.dishka_container.get(PluginRegistry)
    send_ipn = mocker.patch("api.services.ipn_sender.IPNSender.send_invoice_ipn", new_callable=AsyncMock)
    run_hook = mocker.spy(plugin_registry, "run_hook")
    async with app.state.dishka_container(scope=Scope.REQUEST) as container:
        service = await container.get(InvoiceService)
        invoice = await service.get(invoice_data["id"])
        await payment_processor.process_expire_task(invoice, di_context=container)
    assert [call.args[-1] for call in send_ipn.await_args_list] == [InvoiceStatus.EXPIRED]
    assert [call.args[0] for call in run_hook.await_args_list].count("invoice_expired") == 1


async def test_duplicate_expiry_tasks_emit_one_expired_effect(
    app: FastAPI,
    client: TestClient,
    token: str,
    mocker: pytest_mock.MockerFixture,
) -> None:
    invoice_data = await create_invoice(client, token)
    payment_processor = await app.state.dishka_container.get(PaymentProcessor)
    plugin_registry = await app.state.dishka_container.get(PluginRegistry)
    send_ipn = mocker.patch("api.services.ipn_sender.IPNSender.send_invoice_ipn", new_callable=AsyncMock)
    run_hook = mocker.spy(plugin_registry, "run_hook")
    async with app.state.dishka_container(scope=Scope.REQUEST) as locker_container:
        locker_session = await locker_container.get(AsyncSession)
        locker_service = await locker_container.get(InvoiceService)
        invoice = await locker_service.get(invoice_data["id"], atomic_update=True)
        locker_pid = await get_backend_pid(locker_session)
        async with app.state.dishka_container(scope=Scope.REQUEST) as first_container:
            first_session = await first_container.get(AsyncSession)
            first_pid = await get_backend_pid(first_session)
            async with app.state.dishka_container(scope=Scope.REQUEST) as second_container:
                second_session = await second_container.get(AsyncSession)
                second_pid = await get_backend_pid(second_session)
                first_task = asyncio.create_task(payment_processor.process_expire_task(invoice, di_context=first_container))
                second_task: asyncio.Task[None] | None = None
                try:
                    async with app.state.dishka_container(scope=Scope.REQUEST) as observer_container:
                        observer = await observer_container.get(AsyncSession)
                        await wait_until_blocked(observer, blocked_pid=first_pid, blocker_pid=locker_pid)
                        second_task = asyncio.create_task(
                            payment_processor.process_expire_task(invoice, di_context=second_container)
                        )
                        await wait_until_blocked(observer, blocked_pid=second_pid, blocker_pid=first_pid)
                    await locker_session.commit()
                    await asyncio.wait_for(asyncio.gather(first_task, second_task), timeout=10)
                finally:
                    if locker_session.in_transaction():
                        await locker_session.rollback()
                    tasks = [task for task in (first_task, second_task) if task is not None]
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
    assert [call.args[-1] for call in send_ipn.await_args_list].count(InvoiceStatus.EXPIRED) == 1
    assert [call.args[0] for call in run_hook.await_args_list].count("invoice_expired") == 1
