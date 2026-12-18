from app.resource_monitor import ResourceMonitor


def _write(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="ascii")


def test_resource_monitor_reads_rss_and_cgroup_limits_and_caches(tmp_path):
    proc = tmp_path / "proc"
    cgroup = tmp_path / "cgroup"
    _write(proc, "self/statm", "100 25 0 0 0 0 0")
    _write(proc, "self/stat", "42 (worker process) S " + " ".join(["0"] * 10) + "100 50")
    _write(cgroup, "memory.current", "524288")
    _write(cgroup, "memory.max", "1048576")
    _write(cgroup, "cpu.max", "50000 100000")
    _write(cgroup, "cpu.stat", "usage_usec 1000000\nuser_usec 700000\nsystem_usec 300000\n")
    clock_value = [10.0]
    monitor = ResourceMonitor(
        cache_seconds=5,
        proc_root=str(proc),
        cgroup_root=str(cgroup),
        clock=lambda: clock_value[0],
        page_size=4096,
    )

    first = monitor.snapshot()
    assert first["process_rss_bytes"] == 25 * 4096
    assert first["cgroup_memory_current_bytes"] == 524288
    assert first["cgroup_memory_limit_bytes"] == 1048576
    assert first["cgroup_memory_percent"] == 50.0
    assert first["cgroup_cpu_quota_cores"] == 0.5
    assert first["process_cpu_percent_one_core"] is None

    # No reread inside the cache interval, even if source files change.
    _write(cgroup, "memory.current", "900000")
    clock_value[0] = 12.0
    assert monitor.snapshot()["cgroup_memory_current_bytes"] == 524288

    _write(proc, "self/stat", "42 (worker process) S " + " ".join(["0"] * 10) + "150 50")
    _write(cgroup, "cpu.stat", "usage_usec 1500000\n")
    clock_value[0] = 16.0
    second = monitor.snapshot()
    assert second["cgroup_memory_current_bytes"] == 900000
    assert second["process_cpu_percent_one_core"] is not None
    assert second["cgroup_cpu_percent_of_limit"] == 16.67


def test_resource_monitor_handles_unavailable_procfs_and_unlimited_cgroup(tmp_path):
    monitor = ResourceMonitor(
        cache_seconds=0,
        proc_root=str(tmp_path / "missing-proc"),
        cgroup_root=str(tmp_path / "missing-cgroup"),
        clock=lambda: 1.0,
    )
    metrics = monitor.snapshot()
    assert metrics["available"] is False
    assert metrics["process_rss_bytes"] is None
    assert metrics["cgroup_memory_limit_bytes"] is None
    assert metrics["cgroup_cpu_percent_of_limit"] is None


def test_resource_monitor_handles_unlimited_memory_and_cpu(tmp_path):
    proc = tmp_path / "proc"
    cgroup = tmp_path / "cgroup"
    _write(proc, "self/statm", "100 10 0")
    _write(cgroup, "memory.current", "1000")
    _write(cgroup, "memory.max", "max")
    _write(cgroup, "cpu.max", "max 100000")
    monitor = ResourceMonitor(
        proc_root=str(proc), cgroup_root=str(cgroup), clock=lambda: 3.0, page_size=4096
    )
    metrics = monitor.snapshot()
    assert metrics["process_rss_bytes"] == 40960
    assert metrics["cgroup_memory_current_bytes"] == 1000
    assert metrics["cgroup_memory_limit_bytes"] is None
    assert metrics["cgroup_memory_percent"] is None
    assert metrics["cgroup_cpu_quota_cores"] is None
