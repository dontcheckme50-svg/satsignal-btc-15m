import time
from concurrent.futures import ThreadPoolExecutor

from app.multi_exchange import VenueBook


def test_venue_book_trade_flow_snapshot_is_safe_during_concurrent_ingestion():
    venue = VenueBook("TEST", "USD")
    start = time.time() - 5.0
    total = 25000

    def write_trades():
        for index in range(total):
            timestamp = start + index * 0.0001
            side = "buy" if index % 2 == 0 else "sell"
            accepted = venue.ingest_trade(
                timestamp,
                60000.0 + (index % 100) * 0.01,
                0.001,
                side,
            )
            assert accepted
            if index % 32 == 0:
                # Yield so the reader overlaps repeated appends to the deque.
                time.sleep(0)

    reads = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(write_trades)
        while not writer.done():
            snapshot = venue.trade_flow_snapshot(
                now=time.time(),
                windows=(180,),
            )
            window = snapshot["windows"]["180"]
            assert 0 <= window["trade_count"] <= total
            assert (
                window["buy_trade_count"] + window["sell_trade_count"]
                == window["classified_trade_count"]
            )
            reads += 1
        writer.result()

    final = venue.trade_flow_snapshot(now=time.time(), windows=(180,))
    window = final["windows"]["180"]
    assert reads > 0
    assert window["trade_count"] == total
    assert window["buy_trade_count"] == total // 2 + total % 2
    assert window["sell_trade_count"] == total // 2



def test_venue_book_book_and_trade_snapshots_are_safe_during_concurrent_updates():
    venue = VenueBook("TEST", "USD")
    start = time.time() - 3.0
    total = 12000

    def writer():
        for index in range(total):
            bid = 60000.0 + index * 0.001
            venue.update_book(
                {bid: 2.0, bid - 1.0: 1.5, bid - 2.0: 1.0},
                {bid + 2.0: 2.0, bid + 3.0: 1.5, bid + 4.0: 1.0},
                start + index * 0.0001,
            )
            assert venue.ingest_trade(
                start + index * 0.0001,
                bid,
                0.001,
                "buy" if index % 2 == 0 else "sell",
            )
            if index % 64 == 0:
                time.sleep(0)

    reads = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        task = pool.submit(writer)
        while not task.done():
            snapshot = venue.snapshot(now=time.time())
            if snapshot["status"] == "LIVE":
                assert snapshot["levels"] == 3
                assert snapshot["ask"] - snapshot["bid"] == 2.0
            flow = venue.trade_flow_snapshot(now=time.time(), windows=(180,))
            row = flow["windows"]["180"]
            assert row["buy_trade_count"] + row["sell_trade_count"] == row["classified_trade_count"]
            reads += 1
        task.result()

    assert reads > 0
    final = venue.snapshot(now=time.time())
    assert final["levels"] == 3
    assert final["ask"] - final["bid"] == 2.0
