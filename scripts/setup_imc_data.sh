#!/bin/bash

set -e

# Dataset file to download
IMC_DOWNLOAD_BASEURL="https://pages.cs.wisc.edu/~tbenson/IMC_DATA/"
IMC_DOWNLOAD_FILE="univ1_trace.tgz"

# Destination directory
DEST_DIR="data/IMC"
DEST_FILE="imc_data"

help() {
  echo "Download and preprocess IMC dataset file for experiments."
  echo
  echo "Syntax: $0"
}

# Download the file
echo "Downloading..."
echo "${IMC_DOWNLOAD_BASEURL}/${IMC_DOWNLOAD_FILE}"
curl --progress-bar \
  --create-dirs --output-dir "${DEST_DIR}" --output "${IMC_DOWNLOAD_FILE}" \
  --continue-at - \
  "${IMC_DOWNLOAD_BASEURL}/${IMC_DOWNLOAD_FILE}"

# Decompress
echo "Decompressing..."
tar -xzf "${DEST_DIR}/${IMC_DOWNLOAD_FILE}" -C "${DEST_DIR}"

# Extract source IPs to text file
echo "Extracting source IPs from ${IMC_DOWNLOAD_FILE%.*}"
# Remove old output if it exists
rm -f "${DEST_DIR}/${DEST_FILE}"
# Process each pcap part in numeric order (univ1_pt1 .. univ1_pt20)
for i in $(seq 1 20); do
  part="${DEST_DIR}/univ1_pt${i}"
  [[ -f "$part" ]] || continue
  echo "  Processing $(basename "$part")..."
  tmpfile="/tmp/univ1_pt${i}.pcap"
  cp "$part" "$tmpfile"
  tshark -r "$tmpfile" -T fields -E separator=' ' -e ip.src -e ip.dst -e tcp.srcport -e udp.srcport -e tcp.dstport -e udp.dstport -e ip.proto \
    | awk 'NF >= 5 { print $1, $3, $2, $4, $5 }' >> "${DEST_DIR}/${DEST_FILE}"
  rm -f "$tmpfile"
done

echo "Finished"