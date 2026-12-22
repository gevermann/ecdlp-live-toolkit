#!/usr/bin/env bash
# Provision local NVMe RAID-0 (XFS 4K, reflink=0, rmapbt=0, noatime) and build dependencies
# on a rented high-NVMe Linux VM (Azure Standard_L160iaos_v5 138 TB or AWS i7ie.48xlarge 120 TB).
#
# Dry-run by default! Pass --apply to actually assemble the RAID-0 array and format XFS.
set -euo pipefail

APPLY=0
MOUNT_PT="/mnt/nvme0"
MD_DEV="/dev/md0"
DEVS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) APPLY=1; shift ;;
    --mount) [[ $# -ge 2 ]] || { echo "ERROR: --mount requires a value"; exit 1; }; MOUNT_PT="$2"; shift 2 ;;
    --devs)  [[ $# -ge 2 ]] || { echo "ERROR: --devs requires a value"; exit 1; }; DEVS="$2"; shift 2 ;;
    *) echo "Usage: $0 [--apply] [--mount /mnt/nvme0] [--devs '/dev/nvme1n1 ...']"; exit 1 ;;
  esac
done

echo "=== Host CPU & AVX-512 IFMA52 Check ==="
lscpu | grep -E "Model name|CPU\(s\):|Thread\(s\) per core" || true
if grep -qm1 -E '\bavx512ifma\b' /proc/cpuinfo; then
  echo "[ok] avx512ifma supported"
else
  echo "[warn] avx512ifma NOT found"
fi
echo "=== RAM & Existing Block Devices ==="
free -h
lsblk -d -o NAME,SIZE,TYPE,MODEL,MOUNTPOINT

if [[ -z "$DEVS" ]]; then
  echo ""
  echo "Specify exact unmounted local NVMe devices via --devs '/dev/nvme1n1 /dev/nvme2n1 ...'"
  echo "NEVER include the OS disk! Inspect lsblk output above first."
  exit 0
fi

read -r -a DEV_ARR <<< "$DEVS"
COUNT=${#DEV_ARR[@]}
if [[ "$COUNT" -lt 2 ]]; then
  echo "ERROR: RAID-0 requires at least 2 NVMe devices (got $COUNT)"
  exit 1
fi
for dev in "${DEV_ARR[@]}"; do
  if [[ ! -b "$dev" ]]; then
    echo "ERROR: $dev is not a block device"
    exit 1
  fi
  if findmnt -rn --source "$dev" >/dev/null 2>&1 || lsblk -rn -o MOUNTPOINT "$dev" | grep -q '[^[:space:]]'; then
    echo "ERROR: $dev (or a partition on it) is currently mounted! Refusing to touch."
    exit 1
  fi
done

echo ""
echo "Planned RAID-0: $MD_DEV across $COUNT device(s): ${DEV_ARR[*]} -> $MOUNT_PT (XFS 4K, su=1024k, sw=$COUNT, reflink=0, rmapbt=0)"

if [[ "$APPLY" -ne 1 ]]; then
  echo "[dry-run] Re-run with --apply to install deps, build mdadm RAID-0, format XFS, and mount."
  exit 0
fi

read -r -p "DESTRUCTIVE: wipe ${DEV_ARR[*]} and create RAID-0 $MD_DEV? Type YES to continue: " CONFIRM
if [[ "$CONFIRM" != "YES" ]]; then
  echo "Aborted."
  exit 1
fi

sudo apt-get update
sudo apt-get install -y mdadm xfsprogs liburing-dev pkg-config clang g++ make tmux nvme-cli

sudo mdadm --create "$MD_DEV" --level=0 --raid-devices="$COUNT" --chunk=1024 "${DEV_ARR[@]}"
sudo mkfs.xfs -f -b size=4096 -d su=1024k,sw="$COUNT" -m reflink=0,rmapbt=0 "$MD_DEV"
sudo mkdir -p "$MOUNT_PT"
sudo mount -o noatime,nodiratime,largeio,inode64 "$MD_DEV" "$MOUNT_PT"
OWNER="${SUDO_USER:-$USER}"
sudo mkdir -p "$MOUNT_PT/bn128_cc"
sudo chown "$OWNER:$OWNER" "$MOUNT_PT" "$MOUNT_PT/bn128_cc"
df -h "$MOUNT_PT"
echo "[ok] RAID-0 XFS mounted at $MOUNT_PT"
