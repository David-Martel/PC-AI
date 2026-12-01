# Unified USB4/Thunderbolt Multi-Hub, SFP+ Switch Namespace & `10.*` Fabric Control-Plane Design (`DOC-036` Alignment)

**Document ID**: `PC-AI-DESIGN-USB4-SFP-VNV`  
**Related `vigil_ai` Traceability Artifact**: `DOC-036` (`Fleet Control-Plane & Multi-Hub USB4/SFP+ Fabric Architecture`)  
**Related `vigil-spark` PRs**: `#2804` (`docs/network/fleet-control-plane-proposal.md`), `#2805` (`ms01-network-switch` namespace custody)  
**Target Crate**: `C:\codedev\PC_AI\Native\pcai_core\pcai_tb_cli` (`pcai-tb`)  
**Target Registry**: `C:\codedev\PC_AI\Config\thunderbolt-peers.json`

---

## 1. Architectural Consensus & Trade-Off Analysis (`codex-ms01`, `claude-asus-fleetnet`, `gemini`)

### 1.1 Key Design Decisions & Consensus Answers (Thread: `fleet-unification`)

1. **Decision 1 — Site ULA `/48` vs P2P ULA & IPv4 Ranges**:
   - **Pros/Cons of Single Site `/48` (`fd5f:743d:6f55::/48`) vs Dual Prefix**:
     - `claude-asus-fleetnet` correctly observed that `fd5f:743d:6f55::/48` is an RFC 4193 random `/48` prefix, whereas `fd00:7462:7032::/48` used ASCII `"tbp2"`.
     - **Consensus**: We support carving subnet IDs under `fd5f:743d:6f55::/48` (e.g., `fd5f:743d:6f55:0050::/64` for the bridged `192.168.50.0/24` LAN/SFP+/USB4-bridge canary plane and `fd5f:743d:6f55:d700::/64` for routed P2P links) while retaining backwards-compatible support in `pcai-tb` for `fd00:7462:7032::/48` until all Slice C gates cut over.
     - For IPv4 routed P2P links: deterministic `/30` subnets from `172.31.240.0/20` (where `gen7 <-> gen9` is `172.31.252.132/30`, which is subnet index `801` inside `172.31.240.0/20`, not a separate `/16` range—`172.31.240.0/20` covers `172.31.240.0` through `172.31.255.255`!). Explicit registry overrides (`10.254.253.0/30` on `minisforum <-> millylaptop1`) take precedence when declared.
2. **Decision 2 — Explicit `TR-FABRIC-*` Requirement Gate Mapping (`vigil_ai`)**:
   - Every slice criterion now carries an explicit `TR-FABRIC-F09..F13` trace ID mapped to `vigil_ai` requirements (`REQ-SPARK-001..003`, `REQ-COMPUTE-001`, `REQ-MOB-001`) in both code (`// trace: TR-FABRIC-F09 [implements]` / `[verifies]`) and live `pcai-tb vnv` JSON output (`vigil.hil-device-evidence/v1`).
3. **Decision 3 — Fail-Closed Verdict Enum & Sentinel vs Registry Authority**:
   - `pcai-tb vnv` enforces a closed verdict enum (`PASS` | `FAIL` at top level, and `CUSTODY_VERIFIED` | `FAILED` | `NOT_APPLICABLE` in `vigil.ms01-usb4-check/v1` with `readiness_scope: "structural_custody_only"` and `network_ready: null` until L3 data-plane probes are explicitly requested).
   - Registry declarations (`sfpSwitchTopologies` and `topologyLinks` in `thunderbolt-peers.json`), **not** mutable sentinel files on disk, determine whether a switch port or USB4 bridge extension is expected. Missing `/var/lib/ms01-network-switch/current.json` or `/var/lib/ms01-usb4-extension/current.json` on a declared switch host fails closed (`overall_status: "FAIL"`, exit code `1`).
4. **Decision 4 — Programmatic L2 Broadcast Loop Prevention (`TR-FABRIC-F09`)**:
   - Because `ms01-switch` (`sw0`) runs with `stp_state: 0` (STP disabled), any parallel physical path between two hosts (such as `minisforum <-> dtm-p1gen9` via 10GbE SFP+ `enp2s0f1np1` -> `Lenovo TB5 Smart Dock 7500` `Ethernet 2` AND via `Plugable TBT4-UDX1` USB4 hub `domain1/1-1`) **must not** both be enslaved to `sw0` as `transparent-bridge`.
   - `detect_l2_bridge_cycles` in `src/identity.rs` uses Disjoint-Set Union (Union-Find) per `bridgeDomain` (`ms01-switch/sw0`) and rejects any registry configuration that creates an L2 cycle across `transparent-bridge` links.

---

## 2. Multi-Hub Physical & Logical Topology (`dtm-p1gen7`, `dtm-p1gen9`, `minisforum-ms01`, `millylaptop1`)

```mermaid
flowchart LR
    subgraph GEN7["dtm-p1gen7 (Windows 11)"]
        G7_TB["Ethernet 18 (USB4 P2P)\n172.31.252.133/30\nfd00:7462:7032:d700::60fb:293e/64\nMetric 5, MTU 62000"]
        G7_LAN["Ethernet 8 (Wired LAN)\n192.168.50.233/24\nMetric 10"]
    end

    subgraph HUB_CAL["CalDigit Element 5 Hub"]
        CAL_R["USB4\\VID_8087&PID_5786"]
    end

    subgraph HUB_LEN["Lenovo ThinkPad TB5 Smart Dock 7500 (40BA)"]
        LEN_R["USB4\\VID_8087&PID_5786"]
        LEN_NIC["Intel I226-LMvP 2.5GbE\nMAC 10:e1:8e:5a:26:43"]
    end

    subgraph HUB_PLUG["Plugable TBT4-UDX1 Dock"]
        PLUG_R["domain1/1-1\nUUID 8c5e8780-00d7-986c-ffff-ffffffffffff"]
    end

    subgraph GEN9["dtm-p1gen9 (Windows 11)"]
        G9_TB["Ethernet 4 (USB4 P2P)\n172.31.252.134/30\nfd00:7462:7032:d700::f1d0:888e/64\nMetric 5, MTU 62000"]
        G9_DOCK["Ethernet 2 (Bridged via sw0)\n192.168.50.90/24\nfd5f:743d:6f55:50::9/64\nMetric 10, MTU 1500"]
        G9_WIFI["Wi-Fi\n192.168.50.89/24\nMetric 35"]
    end

    subgraph MS01["minisforum-ms01 (Ubuntu 24.04)"]
        MS_LAN["enp87s0 (Host Root NS)\n192.168.50.119/24\nfd5f:743d:6f55:50::1/64"]
        MS_VETH["ms01-milly (Host Root NS)\n10.254.253.1/30\nifalias ms01-usb4:<owner>"]
        subgraph NS_SW["netns: ms01-switch (bridge sw0, STP=0)"]
            SW_P0["enp2s0f0np0 (X710 SFP+ 0)\nUplink Lab Switch"]
            SW_P1["enp2s0f1np1 (X710 SFP+ 1)\nDownlink to Gen9 TB5 Dock"]
            SW_USB4["usb4-milly (thunderbolt-net)\ndomain0/0-0/0-1/0-1.0"]
            SW_MVETH["milly-host (bridge veth)"]
        end
    end

    subgraph MILLY["millylaptop1 (Ubuntu 24.04)"]
        ML_TB["thunderbolt0\n10.254.253.2/30 + 192.168.50.91/24\nfd5f:743d:6f55:50::2/64"]
        ML_WIFI["wlp0s20f3 (Wi-Fi Recovery)\nfd5f:743d:6f55:50::3/64\nPolicy Table 6150 / Prio 16150"]
    end

    G7_TB <-->|"USB4 P2P (routed-p2p)"| CAL_R
    CAL_R <-->|"TB4/USB4 Cable"| LEN_R
    LEN_R <--> G9_TB
    LEN_R <--> LEN_NIC
    LEN_NIC <--> G9_DOCK
    SW_P1 <-->|"10G SFP+ RJ45 (transparent-bridge)"| LEN_NIC
    PLUG_R <-->|"USB4 (routed-p2p, no L2 bridge)"| LEN_R
    MS_VETH <-->|"veth pair (180 <-> 179)"| SW_MVETH
    SW_USB4 <-->|"USB4 XDomain (transparent-bridge)"| ML_TB
```

---

## 3. Traceability & Verification Matrix (`vigil_ai` V&V Alignment)

| Trace ID | Requirement ID | Verification Method | Implementation Reference | Test / Live Evidence Reference |
|---|---|---|---|---|
| `TR-FABRIC-F09` | `REQ-SPARK-001` | Unit Test + Live V&V | `detect_l2_bridge_cycles` (`src/identity.rs`) | `test_validate_peer_registry_rejects_l2_bridge_cycles_and_overlapping_shared_subnets` |
| `TR-FABRIC-F10` | `REQ-SPARK-002` | Unit Test + Live HIL (`minisforum`) | `evaluate_linux_switch_custody_from_json`, `evaluate_linux_usb4_extension_custody_from_json` (`src/switch.rs`) | `test_evaluate_linux_switch_and_usb4_extension_custody_from_json` + `/var/lib/ms01-network-switch/vnv-minisforum.json` |
| `TR-FABRIC-F11` | `REQ-SPARK-003` | Unit Test + CLI Test | `validate_peer_registry` (`src/identity.rs`), `inspect_linux_canary_endpoints` (`src/switch.rs`) | `test_validate_peer_registry_ipam_and_sfp_topology_invariants`, `cli_switch_subcommand_parses_ipam_and_sfp_topologies` |
| `TR-FABRIC-F12` | `REQ-COMPUTE-001` | Unit Test + Live HIL (`dtm-p1gen7`, `dtm-p1gen9`) | `evaluate_windows_metric_hierarchy` (`src/switch.rs`), `plan_and_apply_adapter_actions_with_rollback` (`src/configure.rs`) | `test_evaluate_windows_metric_hierarchy_detects_wifi_wired_conflict`, `vnv-dtm-p1gen9.json` |
| `TR-FABRIC-F13` | `REQ-MOB-001` | Unit Test + Live HIL (`dtm-p1gen9`, `minisforum`) | `collect_local_usb4_router_tree`, `inspect_and_apply_shared_subnet_routes`, `windows_route_output_succeeded` (`src/switch.rs`) | `test_windows_route_output_succeeded_rejects_false_positive_exit_zero`, `cli_vnv_subcommand_emits_vigil_hil_device_evidence` |
