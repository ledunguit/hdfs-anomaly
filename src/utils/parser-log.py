import os
import argparse
import pandas as pd
from logparser import Drain
import re
import ast

parser_args = argparse.ArgumentParser()
parser_args.add_argument("--input_dir", type=str, default=".dataset/hdfs/", help="Thư mục chứa log gốc")
parser_args.add_argument("--log_file", type=str, default="HDFS.log", help="Tên file log gốc")
parser_args.add_argument("--output_dir", type=str, default=".dataset/hdfs/", help="Thư mục lưu structured csv")
args = parser_args.parse_args()

# Config cho Drain
input_dir = args.input_dir
log_file = args.log_file
output_dir = args.output_dir
log_format = "<Date> <Time> <Pid> <Level> <Component>: <Content>"
# Mẫu HDFS:
# 081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865... terminating

parser = Drain.LogParser(
    log_format,
    indir=input_dir,
    outdir=output_dir,
    depth=4,
    st=0.5,
    rex=[
        r"blk_-?\d+",                   # block ID
        r"(\d+\.){3}\d+(:\d+)?",        # IP:port
        r"\d+",                         # số
    ]
)

# Chạy parser; API có thể trả về None nên tự xác định đường dẫn output
parser.parse(log_file)
structured_file = os.path.join(output_dir, f"{log_file}_structured.csv")

# Bổ sung BlockId: ưu tiên từ ParameterList, fallback từ Content
df = pd.read_csv(structured_file)

def extract_block_from_params(param_str):
    if pd.isna(param_str):
        return None
    try:
        parsed = ast.literal_eval(param_str)
    except Exception:
        return None
    if isinstance(parsed, (list, tuple)):
        for token in parsed:
            if isinstance(token, str) and token.startswith("blk_"):
                return token
    return None

def extract_block_from_content(content):
    match = re.search(r"(blk_-?\d+)", str(content))
    return match.group(1) if match else None

if "BlockId" not in df.columns:
    df["BlockId"] = df["ParameterList"].apply(extract_block_from_params)
    df.loc[df["BlockId"].isna(), "BlockId"] = df.loc[df["BlockId"].isna(), "Content"].apply(extract_block_from_content)

# Ghi đè lại structured file để downstream dùng trực tiếp
df.to_csv(structured_file, index=False)
print("Saved structured log with BlockId →", structured_file)