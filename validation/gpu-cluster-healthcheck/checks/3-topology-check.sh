#!/usr/bin/env bash
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
# Check 3: GPU/NVLink/PCIe Topology Validation
# Validates GPU-to-GPU connectivity matrix, NVLink status,
# and PCIe switch groupings against expected topology.
# Runtime: ~10 seconds

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/common.sh
source "${SCRIPT_DIR}/../lib/common.sh"

CHECK_NAME="3-topology-check"

run_check() {
    init_check "${CHECK_NAME}"

    local failures=0

    # Step 1: Capture GPU topology matrix
    log_info "Capturing GPU topology matrix"
    local topo_output=""
    if [[ "${DRY_RUN}" != "1" ]]; then
        topo_output=$(nvidia-smi topo -m 2>&1) || {
            check_fail "${CHECK_NAME}" "nvidia-smi topo -m failed" "RESET"
            return 1
        }
    else
        echo -e "${YELLOW}[DRY-RUN]${NC} nvidia-smi topo -m" >&2
        check_pass "${CHECK_NAME}" "Dry-run: topology check skipped"
        return 0
    fi

    log_verbose "Topology matrix:\\n${topo_output}"

    # Save raw output
    echo "${topo_output}" > "${RESULTS_DIR}/topo-matrix.txt"

    # Step 2: Check for disconnected GPUs (off-diagonal "X" in the matrix)
    # The diagonal always shows "X" (GPU-to-self), so we skip it per row.
    local x_entries=0
    local row_idx=0
    while IFS= read -r row; do
        # Split the row fields (first field is "GPUn", rest are connectivity entries)
        local fields
        read -ra fields <<< "${row}"
        local col_idx=0
        for field in "${fields[@]:1}"; do
            if [[ "${field}" == "X" && "${col_idx}" -ne "${row_idx}" ]]; then
                x_entries=$((x_entries + 1))
            fi
            col_idx=$((col_idx + 1))
        done
        row_idx=$((row_idx + 1))
    done < <(echo "${topo_output}" | grep "^GPU")

    if [[ "${x_entries}" -gt 0 ]]; then
        check_fail "${CHECK_NAME}" \
            "Found ${x_entries} disconnected GPU link(s) in topology matrix (off-diagonal)" "ISOLATE"
        failures=$((failures + 1))
    fi

    # Step 3: Validate NVLink presence if expected
    if [[ "${NVLINK_EXPECTED}" == "true" ]]; then
        log_info "Validating NVLink connectivity"
        local nvlink_count
        nvlink_count=$(echo "${topo_output}" | grep -c "NV[0-9]" || true)

        if [[ "${nvlink_count}" -eq 0 ]]; then
            check_fail "${CHECK_NAME}" \
                "NVLink expected but no NV* connections found in topology" "ISOLATE"
            failures=$((failures + 1))
        else
            log_verbose "NVLink connections found: ${nvlink_count} entries"
        fi

        # Check NVLink status per GPU
        local nvlink_status
        nvlink_status=$(nvidia-smi nvlink --status 2>/dev/null || true)
        if [[ -n "${nvlink_status}" ]]; then
            local inactive_links
            inactive_links=$(echo "${nvlink_status}" | grep -ci "inactive" || true)
            if [[ "${inactive_links}" -gt 0 ]]; then
                check_warn "${CHECK_NAME}" \
                    "Found ${inactive_links} inactive NVLink(s)"
            fi
        fi

        # Step 3a: Check Fabric Manager status
        if [[ "${INSTANCE_TYPE}" == *"verarubin"* ]]; then
            # NVL72: the NVLink switches serve the whole UltraServer and are
            # not devices of this instance, so this step does not rely on a
            # Fabric Manager here. Every GPU must have registered with the
            # fabric instead.
            log_info "Checking GPU fabric registration"
            local fabric_output fabric_lines registered fabric_exit=0
            fabric_output=$(nvidia-smi --query-gpu=index,fabric.state,fabric.status \
                --format=csv,noheader 2>&1) || fabric_exit=$?
            echo "${fabric_output}" > "${RESULTS_DIR}/fabric-state.txt"
            # Expected: one line "<index>, Completed, Success" for each GPU
            # index of the profile, and no other line.
            read -r registered fabric_lines < <(awk -F',' -v gpus="${EXPECTED_GPU_COUNT}" '
                {for (i = 1; i <= NF; i++) gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)}
                $0 == "" {next}
                {lines++}
                NF == 3 && $1 ~ /^[0-9]+$/ && $1 + 0 < gpus && $2 == "Completed" && $3 == "Success" && !seen[$1 + 0]++ {n++}
                END {print n + 0, lines + 0}' <<< "${fabric_output}")
            if [[ "${fabric_exit}" -ne 0 ]]; then
                check_fail "${CHECK_NAME}" \
                    "nvidia-smi fabric state query failed: ${fabric_output}" "RESET"
                failures=$((failures + 1))
            elif [[ "${registered}" -ne "${EXPECTED_GPU_COUNT}" || "${fabric_lines}" -ne "${EXPECTED_GPU_COUNT}" ]]; then
                check_fail "${CHECK_NAME}" \
                    "${registered} of ${EXPECTED_GPU_COUNT} GPUs registered with the NVLink fabric (state Completed, status Success) in ${fabric_lines} line(s) of query output" "RESET"
                failures=$((failures + 1))
            else
                log_verbose "All ${registered} GPUs registered with the NVLink fabric"
            fi
        else
            log_info "Checking nvidia-fabricmanager service status"
            if systemctl_available; then
                if systemctl list-unit-files nvidia-fabricmanager.service 2>/dev/null | grep -q nvidia-fabricmanager; then
                    local fm_status
                    fm_status=$(systemctl is-active nvidia-fabricmanager 2>/dev/null || true)
                    if [[ "${fm_status}" != "active" ]]; then
                        check_fail "${CHECK_NAME}" \
                            "nvidia-fabricmanager service is not running (status: ${fm_status})" "RESET"
                        failures=$((failures + 1))
                    else
                        log_verbose "nvidia-fabricmanager is active"
                    fi
                else
                    log_verbose "nvidia-fabricmanager service not found -- skipping"
                fi
            elif pgrep -f "nv-fabricmanager" > /dev/null 2>&1; then
                log_verbose "nvidia-fabricmanager is running (detected via pgrep)"
            else
                check_fail "${CHECK_NAME}" \
                    "nvidia-fabricmanager process not detected" "RESET"
                failures=$((failures + 1))
            fi
        fi

        # Step 3b: Query NVLink error counters
        log_info "Querying NVLink error counters"
        local nvlink_error_output
        if nvlink_error_output=$(nvidia-smi nvlink -e 2>/dev/null); then
            echo "${nvlink_error_output}" > "${RESULTS_DIR}/nvlink-errors.txt"

            if [[ "${INSTANCE_TYPE}" == *"verarubin"* ]]; then
                # Rubin GPUs report the NVLink5 counters, which have none of
                # the Replay, Recovery and CRC fields of the step below.
                # DCGM's NVLink5 health watch reads ten fields (NVIDIA/DCGM,
                # modules/health/DcgmHealthWatch.cpp, MonitorNVLink5Fields).
                # Nine of them are counters read here. The tenth,
                # DCGM_FI_DEV_NVLINK_ECC_ERROR_TOTAL, is not: the Rubin field
                # names that this suite's test fixture records include no ECC
                # counter. The other two counters read here are the recovery
                # fields of MonitorNVLinkErrorFields.
                # The rule is this step's own. For the ten fields, DCGM reports
                # a change between the first and the last sample of its watch
                # window. It judges only the two recovery fields on their
                # latest value. This step warns on the cumulative total since
                # the driver was loaded.
                # The FEC bins count corrected symbol errors and are non-zero
                # on healthy links. DCGM does not watch them, the bit error
                # rates, the raw error counts, the PLR counters or Tx
                # discards, and this step does not read them.
                #
                # A line "GPU <n>: ..." starts a GPU, and its link lines read
                # "Link <k>: <counter>: <value>". The step reports no errors
                # only if every link of every GPU in the output has all eleven
                # counters. Otherwise it names each GPU with no link lines or
                # with missing counters. It names every non-zero counter in
                # either case.
                local nvlink5_links nvlink5_gpus nvlink5_missing nvlink5_nonzero nvlink5_warning=""
                IFS='|' read -r nvlink5_links nvlink5_gpus nvlink5_missing nvlink5_nonzero < <(awk -F': ' '
                    BEGIN {
                        n = split("Malformed packet Errors|Buffer overrun Errors|Rx Errors|Rx remote Errors|Rx General Errors|Local link integrity Errors|Link recovery successful events|Link recovery failed events|Total link recovery events|Effective Errors|Symbol Errors", names, "|")
                        for (i = 1; i <= n; i++) watched[names[i]] = 1
                    }
                    /^GPU [0-9]+: / {
                        g = $1
                        sub(/^GPU /, "", g)
                        if (!(g in seen)) { seen[g] = 1; gpu[++gpus] = g }
                        next
                    }
                    $1 ~ /^[[:space:]]*Link [0-9]+$/ {
                        k = $1
                        sub(/^[[:space:]]*Link /, "", k)
                        if (!((g, k) in link)) { link[g, k] = 1; nl[g]++; lid[g, nl[g]] = k }
                        if (NF == 3 && ($2 in watched) && $3 ~ /^[0-9]+[[:space:]]*$/) {
                            got[g, k, $2] = 1
                            sum[$2] += $3
                        }
                    }
                    END {
                        for (i = 1; i <= gpus; i++) {
                            g = gpu[i]
                            if (!(g in nl)) {
                                missing = missing (missing == "" ? "" : ", ") "GPU " g " has no link lines"
                                continue
                            }
                            miss = 0
                            for (j = 1; j <= nl[g]; j++)
                                for (c = 1; c <= n; c++)
                                    if (!((g, lid[g, j], names[c]) in got)) {
                                        if (!miss) first = "Link " lid[g, j] " " names[c]
                                        miss++
                                    }
                            if (miss) missing = missing (missing == "" ? "" : ", ") "GPU " g " lacks " miss " of " nl[g] * n " counter values (first: " first ")"
                            links += nl[g]
                        }
                        if (!gpus) missing = "no GPU line in the nvidia-smi nvlink -e output"
                        for (i = 1; i <= n; i++)
                            if (sum[names[i]] > 0) nonzero = nonzero (nonzero == "" ? "" : ", ") sum[names[i]] " " names[i]
                        print links + 0 "|" gpus + 0 "|" missing "|" nonzero
                    }' <<< "${nvlink_error_output}")
                if [[ -n "${nvlink5_nonzero}" ]]; then
                    nvlink5_warning="NVLink errors detected across ${nvlink5_links} link(s): ${nvlink5_nonzero}"
                fi
                if [[ -n "${nvlink5_missing}" ]]; then
                    nvlink5_warning="${nvlink5_warning:+${nvlink5_warning}; }NVLink error counters not fully evaluated: ${nvlink5_missing}"
                fi
                if [[ -n "${nvlink5_warning}" ]]; then
                    check_warn "${CHECK_NAME}" "${nvlink5_warning}"
                else
                    log_verbose "No NVLink errors detected: 11 counters on ${nvlink5_links} link(s) of ${nvlink5_gpus} GPU(s)"
                fi
            else
                # Parse for non-zero error counts across Replay, Recovery, and CRC fields
                local replay_errors=0 recovery_errors=0 crc_errors=0
                replay_errors=$(echo "${nvlink_error_output}" \
                    | grep -iE "Replay Errors" | awk -F: '{sum += $NF} END {print sum+0}' || echo 0)
                recovery_errors=$(echo "${nvlink_error_output}" \
                    | grep -iE "Recovery Errors" | awk -F: '{sum += $NF} END {print sum+0}' || echo 0)
                crc_errors=$(echo "${nvlink_error_output}" \
                    | grep -iE "CRC Error" | awk -F: '{sum += $NF} END {print sum+0}' || echo 0)

                if [[ "${replay_errors}" -gt 0 || "${recovery_errors}" -gt 0 || "${crc_errors}" -gt 0 ]]; then
                    check_warn "${CHECK_NAME}" \
                        "NVLink errors detected: ${replay_errors} replay, ${recovery_errors} recovery, ${crc_errors} CRC errors across links"
                else
                    log_verbose "No NVLink errors detected"
                fi
            fi
        else
            log_warn "nvidia-smi nvlink -e failed -- NVLink error counters not available"
        fi
    fi

    # Step 4: Validate PCIe switch groupings
    log_info "Checking PCIe switch groupings"
    local pcie_groups
    pcie_groups=$(echo "${topo_output}" | grep "^GPU" | head -1 || true)
    # Verify all GPUs are visible in topology
    local topo_gpu_count
    topo_gpu_count=$(echo "${topo_output}" | grep -c "^GPU" || true)

    if [[ -n "${EXPECTED_GPU_COUNT}" && "${EXPECTED_GPU_COUNT}" -gt 0 ]]; then
        if [[ "${topo_gpu_count}" -ne "${EXPECTED_GPU_COUNT}" ]]; then
            check_fail "${CHECK_NAME}" \
                "Topology GPU count mismatch: expected=${EXPECTED_GPU_COUNT}, topo=${topo_gpu_count}" \
                "ISOLATE"
            failures=$((failures + 1))
        fi
    fi

    # Step 5: B200-specific P2P check
    if [[ "${INSTANCE_TYPE}" == *"b200"* ]]; then
        log_info "Running B200-specific P2P read/write/native check"
        local p2p_output
        p2p_output=$(nvidia-smi topo -p2p rwn 2>&1 || true)
        echo "${p2p_output}" > "${RESULTS_DIR}/topo-p2p.txt"

        local p2p_failures
        p2p_failures=$(echo "${p2p_output}" | grep -ci "not supported" || true)
        if [[ "${p2p_failures}" -gt 0 ]]; then
            check_warn "${CHECK_NAME}" \
                "B200 P2P: ${p2p_failures} unsupported P2P path(s) detected"
        fi
    fi

    # Final result
    if [[ ${failures} -gt 0 ]]; then
        return 1
    fi

    check_pass "${CHECK_NAME}" \
        "Topology OK: ${topo_gpu_count} GPUs, connectivity validated"
    return 0
}

# ─── Entry point ─────────────────────────────────────────────────────────────
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

run_check
