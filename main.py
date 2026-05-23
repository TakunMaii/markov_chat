from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import DefaultDict


BOS = "\u0002"
EOS = "\u0003"


TransitionTable = DefaultDict[str, Counter[str]]


def normalize_line(line: str) -> str:
    stripped = line.strip()
    return " ".join(stripped.split())


def build_model_from_file(input_path: Path, order: int) -> dict:
    if order < 1:
        raise ValueError("order must be greater than 0")

    transitions: TransitionTable = defaultdict(Counter)
    start_states: Counter[str] = Counter()
    line_count = 0
    char_count = 0

    with input_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = normalize_line(raw_line)
            if not line:
                continue

            line_count += 1
            char_count += len(line)

            padded = BOS * order + line + EOS
            start_states[padded[:order]] += 1

            for index in range(len(padded) - order):
                state = padded[index : index + order]
                next_char = padded[index + order]
                transitions[state][next_char] += 1

    if not transitions:
        raise ValueError("training data is empty after normalization")

    serialized_transitions = {
        state: dict(counter) for state, counter in transitions.items()
    }

    return {
        "order": order,
        "bos": BOS,
        "eos": EOS,
        "stats": {
            "lines": line_count,
            "chars": char_count,
            "states": len(serialized_transitions),
        },
        "start_states": dict(start_states),
        "transitions": serialized_transitions,
    }


def weighted_choice(counter: dict[str, int], rng: random.Random) -> str:
    total = sum(counter.values())
    pick = rng.randint(1, total)
    seen = 0

    for char, weight in counter.items():
        seen += weight
        if seen >= pick:
            return char

    raise RuntimeError("failed to choose a weighted character")


def fallback_state(
    state: str,
    transitions: dict[str, dict[str, int]],
    start_states: dict[str, int],
) -> str | None:
    if state in transitions:
        return state

    for index in range(1, len(state)):
        candidate = state[index:]
        for known_state in transitions:
            if known_state.endswith(candidate):
                return known_state

    if start_states:
        return max(start_states, key=start_states.get)

    return None


def postprocess(text: str) -> str:
    return text.replace(BOS, "").replace(EOS, "").strip()


def generate_text(
    model: dict,
    seed: str,
    max_length: int,
    rng: random.Random,
) -> str:
    order = int(model["order"])
    eos = model["eos"]
    transitions: dict[str, dict[str, int]] = model["transitions"]
    start_states: dict[str, int] = model["start_states"]

    if seed:
        initial = (BOS * order + seed)[-order:]
    else:
        initial = weighted_choice(start_states, rng)

    current_state = fallback_state(initial, transitions, start_states)
    if current_state is None:
        raise ValueError("model has no usable states")

    output = []
    if seed:
        output.append(seed)
    else:
        output.append(current_state.replace(BOS, ""))

    seen_windows: Counter[str] = Counter()

    while len("".join(output)) < max_length:
        current_state = fallback_state(current_state, transitions, start_states)
        if current_state is None:
            break

        next_options = transitions.get(current_state)
        if not next_options:
            break

        next_char = weighted_choice(next_options, rng)
        if next_char == eos:
            break

        tentative = "".join(output) + next_char
        window = tentative[-order:]
        if window and seen_windows[window] >= 3:
            break

        seen_windows[window] += 1
        output.append(next_char)
        current_state = (current_state + next_char)[-order:]

    return postprocess("".join(output))


def save_model(model: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(model, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def load_model(model_path: Path) -> dict:
    return json.loads(model_path.read_text(encoding="utf-8"))


def prompt_text(message: str, default: str | None = None) -> str:
    prompt = message if default is None else f"{message} [{default}]"
    value = input(f"{prompt}: ").strip()
    return value or (default or "")


def prompt_int(message: str, default: int) -> int:
    while True:
        raw = prompt_text(message, str(default))
        try:
            return int(raw)
        except ValueError:
            print("请输入有效整数。")


def print_menu() -> None:
    print()
    print("Easy Chatbot")
    print("1. 训练模型")
    print("2. 生成文本")
    print("3. 交互聊天")
    print("4. 查看当前默认路径")
    print("0. 退出")


def run_tui() -> int:
    default_input = Path("traindata.txt")
    default_model = Path("models/markov_model.json")
    default_order = 4
    default_max_length = 60
    default_seed_length = 4

    while True:
        print_menu()
        choice = input("请选择功能: ").strip()

        if choice == "0":
            return 0

        if choice == "1":
            input_path = Path(prompt_text("训练数据文件路径", str(default_input)))
            output_path = Path(prompt_text("模型输出路径", str(default_model)))
            order = prompt_int("马尔可夫链阶数", default_order)

            try:
                model = build_model_from_file(input_path, order)
                save_model(model, output_path)
            except FileNotFoundError:
                print(f"找不到文件: {input_path}")
                continue
            except ValueError as exc:
                print(f"训练失败: {exc}")
                continue

            default_input = input_path
            default_model = output_path
            default_order = order
            stats = model["stats"]
            print(
                f"训练完成，模型已保存到 {output_path} "
                f"(lines={stats['lines']}, chars={stats['chars']}, states={stats['states']})"
            )
            continue

        if choice == "2":
            model_path = Path(prompt_text("模型文件路径", str(default_model)))
            seed = prompt_text("输入种子，可留空", "")
            max_length = prompt_int("最大生成长度", default_max_length)

            try:
                model = load_model(model_path)
                result = generate_text(model, seed, max_length, random.Random())
            except FileNotFoundError:
                print(f"找不到模型文件: {model_path}")
                continue
            except ValueError as exc:
                print(f"生成失败: {exc}")
                continue

            default_model = model_path
            default_max_length = max_length
            print()
            print("生成结果:")
            print(result or "...")
            continue

        if choice == "3":
            model_path = Path(prompt_text("模型文件路径", str(default_model)))
            max_length = prompt_int("每次回复最大长度", default_max_length)
            seed_length = prompt_int("从输入末尾取多少个字符做种子", default_seed_length)

            try:
                model = load_model(model_path)
            except FileNotFoundError:
                print(f"找不到模型文件: {model_path}")
                continue

            default_model = model_path
            default_max_length = max_length
            default_seed_length = seed_length

            print("进入聊天模式，输入 /exit 返回主菜单。")
            rng = random.Random()
            while True:
                try:
                    user_input = input("> ").strip()
                except EOFError:
                    print()
                    return 0

                if not user_input:
                    continue
                if user_input == "/exit":
                    break

                seed = user_input[-seed_length:]
                reply = generate_text(model, seed, max_length, rng)
                print(reply or "...")
            continue

        if choice == "4":
            print(f"训练数据默认路径: {default_input}")
            print(f"模型默认路径: {default_model}")
            print(f"默认阶数: {default_order}")
            print(f"默认最大生成长度: {default_max_length}")
            print(f"默认聊天种子长度: {default_seed_length}")
            continue

        print("无效选项，请重新输入。")


def run_train(args: argparse.Namespace) -> int:
    model = build_model_from_file(args.input, args.order)
    save_model(model, args.output)
    stats = model["stats"]
    print(
        f"trained model saved to {args.output} "
        f"(lines={stats['lines']}, chars={stats['chars']}, states={stats['states']})"
    )
    return 0


def run_generate(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    rng = random.Random(args.random_seed)
    print(generate_text(model, args.seed, args.max_length, rng))
    return 0


def run_chat(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    rng = random.Random(args.random_seed)

    print("输入内容后按回车，输入 /exit 退出。")
    while True:
        try:
            user_input = input("> ").strip()
        except EOFError:
            print()
            return 0

        if not user_input:
            continue
        if user_input == "/exit":
            return 0

        seed = user_input[-args.seed_length :]
        reply = generate_text(model, seed, args.max_length, rng)
        print(reply or "...")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="4阶字符级马尔可夫链聊天生成器")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="从文本训练模型")
    train_parser.add_argument(
        "--input",
        type=Path,
        default=Path("traindata.txt"),
        help="训练数据文件路径",
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/markov_model.json"),
        help="模型输出路径",
    )
    train_parser.add_argument(
        "--order",
        type=int,
        default=4,
        help="马尔可夫链阶数，默认 4",
    )
    train_parser.set_defaults(func=run_train)

    generate_parser = subparsers.add_parser("generate", help="生成一段文本")
    generate_parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/markov_model.json"),
        help="模型文件路径",
    )
    generate_parser.add_argument(
        "--seed",
        default="",
        help="生成种子，通常输入几个起始字符",
    )
    generate_parser.add_argument(
        "--max-length",
        type=int,
        default=60,
        help="最大生成长度",
    )
    generate_parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="随机种子，便于复现输出",
    )
    generate_parser.set_defaults(func=run_generate)

    chat_parser = subparsers.add_parser("chat", help="进入交互式聊天")
    chat_parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/markov_model.json"),
        help="模型文件路径",
    )
    chat_parser.add_argument(
        "--max-length",
        type=int,
        default=60,
        help="每次回复的最大长度",
    )
    chat_parser.add_argument(
        "--seed-length",
        type=int,
        default=4,
        help="从用户输入末尾截取多少个字符作为种子",
    )
    chat_parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="随机种子，便于复现输出",
    )
    chat_parser.set_defaults(func=run_chat)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        return run_tui()

    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"file not found: {exc.filename}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
