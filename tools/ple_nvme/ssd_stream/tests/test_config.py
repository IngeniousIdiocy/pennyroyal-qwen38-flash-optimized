import hashlib
import json
from argparse import Namespace

import pytest
from sglang_ssd_stream import config


def _artifact(tmp_path, *, table_bytes=b"a" * 160, path="ple/table.bin"):
    root = tmp_path / "model"
    table = root / path
    table.parent.mkdir(parents=True)
    table.write_bytes(table_bytes)
    manifest = root / "ssd-stream.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "sglang-ssd-stream",
                "version": 1,
                "tables": [
                    {
                        "layer": 0,
                        "path": path,
                        "sha256": hashlib.sha256(table_bytes).hexdigest(),
                        "dtype": "float8_e4m3fn",
                        "rows": 1,
                        "columns": 160,
                        "row_start": 0,
                        "bytes": 160,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return root, manifest, table


def test_manifest_resolves_immutable_table(tmp_path):
    _, manifest, table = _artifact(tmp_path)

    resolved = config.load_manifest(manifest)

    assert resolved.manifest_path == manifest.resolve()
    assert resolved.table_for_layer(0).path == table.resolve()
    assert resolved.table_for_layer(0).sha256 == hashlib.sha256(b"a" * 160).hexdigest()


def test_manifest_keeps_huggingface_snapshot_as_relative_root(tmp_path):
    blob_root = tmp_path / "blobs"
    blob_root.mkdir()
    table_blob = blob_root / "table"
    table_blob.write_bytes(b"a" * 160)
    manifest_blob = blob_root / "manifest"
    manifest_blob.write_text(
        json.dumps(
            {
                "format": "sglang-ssd-stream",
                "version": 1,
                "tables": [
                    {
                        "layer": 0,
                        "path": "ple/table.bin",
                        "sha256": "1" * 64,
                        "dtype": "float8_e4m3fn",
                        "rows": 1,
                        "columns": 160,
                        "bytes": 160,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    (snapshot / "ple").mkdir(parents=True)
    (snapshot / "ssd-stream.json").symlink_to(manifest_blob)
    (snapshot / "ple" / "table.bin").symlink_to(table_blob)

    resolved = config.load_manifest(snapshot / "ssd-stream.json")

    assert resolved.manifest_path == snapshot / "ssd-stream.json"
    assert resolved.table_for_layer(0).path == table_blob


def test_cli_pins_huggingface_snapshot_without_changing_table_identity(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("SGLANG_SSD_STREAM_CONFIG", raising=False)
    _, manifest, _ = _artifact(tmp_path)
    commit = "7b719225242aacd3dbd3f9407468c2ee9a9d2594"
    monkeypatch.setattr(
        config,
        "_resolve_artifact",
        lambda model_path, revision: (manifest, commit),
    )
    namespace = Namespace(
        model_path="garnermccloud/Qwen3.8-Flash-Next-NVFP4-SSD-Stream",
        revision=None,
        ple_offload_embedding=False,
        cpu_offload_gb=0,
        offload_group_size=-1,
        disable_cuda_graph=False,
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
        cuda_graph_backend_decode=None,
        cuda_graph_backend_prefill=None,
        speculative_algorithm=None,
        startup_weight_load_mode="normal",
    )

    config.configure_cli(namespace)

    resolved = config.get_config()
    assert namespace.revision == commit
    assert namespace.ple_offload_embedding is False
    assert config.grouped_cpu_offload_enabled() is False
    assert resolved.table_for_layer(0).sha256 == hashlib.sha256(b"a" * 160).hexdigest()


def test_cpu_offload_requires_graphs_and_mtp_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("SGLANG_SSD_STREAM_CONFIG", raising=False)
    _, manifest, _ = _artifact(tmp_path)
    monkeypatch.setattr(
        config,
        "_resolve_artifact",
        lambda model_path, revision: (manifest, "a" * 40),
    )
    namespace = Namespace(
        model_path="prepared",
        revision=None,
        ple_offload_embedding=True,
        cpu_offload_gb=0,
        offload_group_size=1,
        disable_cuda_graph=False,
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        speculative_algorithm=None,
        startup_weight_load_mode="normal",
    )

    config.configure_cli(namespace)

    assert namespace.ple_offload_embedding is False
    assert config.grouped_cpu_offload_enabled() is True

    namespace.speculative_algorithm = "NEXTN"
    with pytest.raises(ValueError, match="does not support MTP"):
        config.configure_cli(namespace)


def test_manifest_rejects_wrong_table_size(tmp_path):
    _, manifest, _ = _artifact(tmp_path, table_bytes=b"short")

    with pytest.raises(ValueError, match="has 5 bytes, expected 160"):
        config.load_manifest(manifest)


def test_manifest_rejects_parent_path(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    manifest = root / "ssd-stream.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "sglang-ssd-stream",
                "version": 1,
                "tables": [
                    {
                        "layer": 0,
                        "path": "../table.bin",
                        "sha256": "1" * 64,
                        "dtype": "float8_e4m3fn",
                        "rows": 1,
                        "columns": 160,
                        "bytes": 160,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must stay inside"):
        config.load_manifest(manifest)


GIB = 1024**3


def _ram_table_case(tmp_path, monkeypatch, *, mem_available, cgroup=None, env=None):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: 65000000 kB\nMemAvailable: {mem_available // 1024} kB\n")
    proc_cgroup = tmp_path / "cgroup"
    cgroup_root = tmp_path / "sys-fs-cgroup"
    unit = cgroup_root / "system.slice" / "server.service"
    unit.mkdir(parents=True, exist_ok=True)
    proc_cgroup.write_text("0::/system.slice/server.service\n")
    if cgroup is not None:
        limit, current, file_bytes = cgroup
        (unit / "memory.max").write_text(f"{limit}\n")
        (unit / "memory.current").write_text(f"{current}\n")
        (unit / "memory.stat").write_text(f"anon 1\nfile {file_bytes}\nshmem 0\n")
    monkeypatch.setattr(config, "_MEMINFO", meminfo)
    monkeypatch.setattr(config, "_PROC_CGROUP", proc_cgroup)
    monkeypatch.setattr(config, "_CGROUP_ROOT", cgroup_root)
    if env is None:
        monkeypatch.delenv("SGLANG_SSD_STREAM_RAM_TABLE", raising=False)
    else:
        monkeypatch.setenv("SGLANG_SSD_STREAM_RAM_TABLE", env)
    config.ram_table_enabled.cache_clear()
    table = config.SSDStreamTable(
        layer=0,
        path=tmp_path / "layer-0.bin",
        sha256="0" * 64,
        dtype="float8_e4m3fn",
        rows=1,
        columns=1,
        row_start=0,
        nbytes=int(47.68 * GIB),
    )
    return config.ram_table_enabled(
        config.SSDStreamConfig(manifest_path=tmp_path / "m.json", tables=(table,))
    )


def test_ram_table_auto_on_with_enough_memory(tmp_path, monkeypatch):
    # MemAvailable observed before the table load on a 62 GiB WSL2 guest.
    assert _ram_table_case(tmp_path, monkeypatch, mem_available=int(56.68 * GIB))


def test_ram_table_auto_off_on_small_host(tmp_path, monkeypatch):
    assert not _ram_table_case(tmp_path, monkeypatch, mem_available=40 * GIB)


def test_ram_table_auto_respects_cgroup_limit(tmp_path, monkeypatch):
    # 44 GiB MemoryMax with 6 GiB used, 2 GiB of it page cache: 40 GiB headroom.
    assert not _ram_table_case(
        tmp_path,
        monkeypatch,
        mem_available=56 * GIB,
        cgroup=(44 * GIB, 6 * GIB, 2 * GIB),
    )
    # Page cache counts as reclaimable: a 60 GiB cap with 30 GiB of cache is fine.
    assert _ram_table_case(
        tmp_path,
        monkeypatch,
        mem_available=58 * GIB,
        cgroup=(60 * GIB, 33 * GIB, 30 * GIB),
    )


def test_ram_table_explicit_values_override_auto(tmp_path, monkeypatch):
    assert _ram_table_case(tmp_path, monkeypatch, mem_available=1 * GIB, env="1")
    assert not _ram_table_case(tmp_path, monkeypatch, mem_available=500 * GIB, env="0")
    assert _ram_table_case(tmp_path, monkeypatch, mem_available=60 * GIB, env="auto")


def test_ram_table_rejects_unknown_value(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="must be 1, 0 or auto"):
        _ram_table_case(tmp_path, monkeypatch, mem_available=60 * GIB, env="true")
