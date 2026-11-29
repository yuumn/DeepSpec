"""Convert training conversations to a single Parquet file in JSONL order."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from deepspec.data import ConversationCollator


TOKEN_SCHEMA = pa.schema([
    ("input_ids", pa.list_(pa.int32())),
    ("attention_mask", pa.list_(pa.uint8())),
    ("loss_mask", pa.list_(pa.uint8())),
])
MIN_LOSS_TOKENS = 14


def line_boundaries(path, num_workers):
    """Split by byte offset, moving each boundary to the start of a JSONL row."""
    size = path.stat().st_size
    offsets = [0]
    with path.open("rb") as source:
        for index in range(1, num_workers):
            offset = size * index // num_workers
            if offset > offsets[-1]:
                source.seek(offset - 1)
                source.readline()
                offsets.append(source.tell())
    if offsets[-1] != size or size == 0:
        offsets.append(size)
    return offsets


def write_shard(args, shard, start, end):
    collator = ConversationCollator(
        tokenizer=AutoTokenizer.from_pretrained(args.model_path),
        chat_template=args.chat_template,
        max_length=args.max_length,
        min_loss_tokens=MIN_LOSS_TOKENS,
    )
    rows = {key: [] for key in TOKEN_SCHEMA.names}
    seen = kept = 0
    with args.train_data_path.open("rb") as source, pa.ipc.new_stream(shard, TOKEN_SCHEMA) as writer:
        source.seek(start)
        while (offset := source.tell()) < end:
            try:
                record = json.loads(source.readline())
                feature = collator._process_feature(record)
            except Exception as exc:
                raise ValueError(f"Invalid record in {args.train_data_path} at byte {offset}") from exc
            seen += 1
            if feature is None:
                continue
            kept += 1
            for key, values in rows.items():
                values.append(feature[key].numpy())
            if len(rows["input_ids"]) == 128:
                writer.write_table(pa.Table.from_pydict(rows, schema=TOKEN_SCHEMA))
                for values in rows.values():
                    values.clear()
        if rows["input_ids"]:
            writer.write_table(pa.Table.from_pydict(rows, schema=TOKEN_SCHEMA))
    return seen, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data-path", type=Path, required=True)
    parser.add_argument("--model-path", required=True, help="Target model tokenizer directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for cache_tokens.parquet")
    parser.add_argument("--chat-template", default="qwen")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()
    if args.num_workers < 1 or args.max_length < 1:
        parser.error("--num-workers and --max-length must be positive")
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output must be a new or empty directory: {output}")
    offsets = line_boundaries(args.train_data_path, args.num_workers)
    print(f"Tokenizing {args.train_data_path} with {len(offsets) - 1} worker(s)", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".token-cache-") as tmp:
        stage = Path(tmp) / "cache"
        stage.mkdir()
        shards = [Path(tmp) / f"part-{i}.arrow" for i in range(len(offsets) - 1)]
        with ProcessPoolExecutor(max_workers=len(offsets) - 1) as pool:
            jobs = [
                pool.submit(write_shard, args, shard, start, end)
                for shard, start, end in zip(shards, offsets[:-1], offsets[1:], strict=True)
            ]
            counts = [job.result() for job in jobs]
        seen = sum(count for count, _ in counts)
        kept = sum(count for _, count in counts)
        metadata = {
            "train_data_path": str(args.train_data_path.resolve()),
            "model_path": args.model_path,
            "chat_template": args.chat_template,
            "max_length": args.max_length,
            "min_loss_tokens": MIN_LOSS_TOKENS,
            "input_records": seen,
            "kept_records": kept,
            "filtered_records": seen - kept,
        }
        with pq.ParquetWriter(
            stage / "cache_tokens.parquet", TOKEN_SCHEMA, compression="zstd", use_dictionary=False
        ) as writer:
            # Each shard covers a contiguous JSONL range. Merge in source order.
            for shard in shards:
                with pa.ipc.open_stream(shard) as reader:
                    for batch in reader:
                        writer.write_batch(batch)
                shard.unlink()
            writer.add_key_value_metadata({"manifest": json.dumps(metadata)})
        stage.rename(output)
    print(f"Read {seen:,}, kept {kept:,}, filtered {seen - kept:,}. Saved to {output / 'cache_tokens.parquet'}")


if __name__ == "__main__":
    main()
