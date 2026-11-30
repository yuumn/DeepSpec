"""Export token-level speculative decoding traces in evaluation sample order."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch
import torch.distributed as dist


# Column A holds the prompt on each worksheet.
TOKENS_PER_SHEET = 16_384 - 1


class DraftRound(NamedTuple):
    first_output_index: int  # zero-based index of the first predicted output token
    token_ids: list[int]
    submitted: int
    accepted: int


def token_cells(output_ids, rounds, describe_token):
    attempts = [[] for _ in output_ids]
    for round_number, draft in enumerate(rounds, start=1):
        for offset, candidate in enumerate(draft.token_ids):
            index = draft.first_output_index + offset
            if index >= len(output_ids):  # EOS or generation length cutoff
                break
            if offset >= draft.submitted:
                verification = "confidence_filtered"
            elif offset < draft.accepted:
                verification = "accepted"
            elif offset == draft.accepted:
                verification = "rejected"
            else:
                verification = "unverified"
            attempts[index].append({
                "round": round_number,
                "position": offset + 1,
                **describe_token(candidate),
                "correct": candidate == output_ids[index],
                "verification": verification,
            })

    for token_id, drafts in zip(output_ids, attempts):
        yield json.dumps({**describe_token(token_id), "drafts": drafts}, ensure_ascii=False)


@contextmanager
def _output_sheets(args, dataset_name, max_tokens):
    import xlsxwriter

    directory = Path(args.excel_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    target = Path(args.target_name_or_path).name
    draft = Path(args.draft_name_or_path).name
    path = directory / f"{target}_{draft}_{dataset_name}_temp{args.temperature}_{timestamp}.xlsx"
    with TemporaryDirectory(dir=directory, prefix=".deepspec-") as staging:
        temporary_path = Path(staging) / "output.xlsx"
        options = {"constant_memory": True, "tmpdir": staging, "use_zip64": True}
        with xlsxwriter.Workbook(temporary_path, options) as book:
            book.set_properties({
                "title": dataset_name,
                "comments": (
                    f"Target: {args.target_name_or_path}\n"
                    f"Draft: {args.draft_name_or_path}\nTemperature: {args.temperature}"
                ),
            })
            header = book.add_format({"bold": True})
            sheets = []
            for start in range(0, max(1, max_tokens), TOKENS_PER_SHEET):
                sheet = book.add_worksheet("tokens" if start == 0 else f"tokens_{start + 1}")
                sheets.append(sheet)
                sheet.freeze_panes(1, 1)
                sheet.set_column(0, 0, 65)
                count = min(TOKENS_PER_SHEET, max_tokens - start)
                if count:
                    sheet.set_column(1, count, 50)
                sheet.write_string(0, 0, "prompt", header)
                for offset in range(count):
                    sheet.write_string(0, offset + 1, f"token_{start + offset + 1}", header)
            yield sheets
        temporary_path.replace(path)
    print(f"Wrote token traces to {path}", flush=True)


def _write_text(sheet, row, col, value):
    # write_string preserves literal prompts beginning with '=' and URLs.
    status = sheet.write_string(row, col, value)
    if status != 0:
        raise ValueError(
            f"Excel cannot store the full value at sheet {sheet.name}, row {row + 1}, "
            f"column {col + 1} (32,767 characters per cell, 1,048,576 rows per sheet)."
        )


def save_dataset_workbook(*, args, dataset_name, dataset, responses, tokenizer, device):
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_max = max((r.num_output_tokens for r in responses), default=0)
    longest = torch.tensor(local_max, device=device)
    dist.all_reduce(longest, op=dist.ReduceOp.MAX)

    @lru_cache(maxsize=16384)
    def describe_token(token_id):
        return {
            "token_id": token_id,
            "token": tokenizer.convert_ids_to_tokens(token_id),
            "text": tokenizer.decode(
                [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False,
            ),
        }

    workbook = _output_sheets(args, dataset_name, longest.item()) if rank == 0 else nullcontext()
    with workbook as sheets:
        # Gather one sample per worker at a time. Strided shards interleave in
        # evaluation order, including the last group when some ranks have no row.
        for local_idx, start in enumerate(range(0, len(dataset), world_size)):
            sample = None
            if local_idx < len(responses):
                response = responses[local_idx]
                output_ids = response.output_ids[0, response.num_input_tokens:].tolist()
                sample = (output_ids, response.draft_rounds)
            if world_size == 1:
                group = [sample]
            else:
                group = [None] * world_size if rank == 0 else None
                dist.gather_object(sample, group, dst=0)
            if rank != 0:
                continue
            for idx, result in enumerate(group, start=start):
                if result is None:
                    continue
                output_ids, rounds = result
                for sheet in sheets:
                    _write_text(sheet, idx + 1, 0, dataset[idx]["turns"][0])
                for index, cell in enumerate(token_cells(output_ids, rounds, describe_token)):
                    sheet_index, offset = divmod(index, TOKENS_PER_SHEET)
                    _write_text(sheets[sheet_index], idx + 1, offset + 1, cell)
