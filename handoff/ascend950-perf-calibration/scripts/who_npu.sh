#!/bin/bash
npu-smi info | sed -n '/Process id/,$p' | grep -E '^\| [0-9]+ +\|' | awk '{print $2, $4, $5, $6}' | sort | uniq -c | sort -rn | head -20
