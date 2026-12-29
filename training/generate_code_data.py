"""Generate a starter Rust / React-TypeScript / Flutter-Dart instruction dataset.

Every sample is produced by a parametrized template (entity names, fields, types,
values and phrasing vary), rows are de-duplicated, and a held-out validation split
is written next to the training file:

    py training/generate_code_data.py --samples 600
    # -> data/code_train.csv + data/code_val.csv

Pure standard library; safe to run without torch.
"""

import argparse
import csv
import random
from pathlib import Path

ENTITIES = {
    "User": "用户",
    "Order": "订单",
    "Product": "商品",
    "Book": "图书",
    "Device": "设备",
    "Ticket": "工单",
    "Employee": "员工",
    "Sensor": "传感器",
    "Invoice": "发票",
    "Course": "课程",
}

RUST_FIELDS = [
    ("id", "u64"),
    ("name", "String"),
    ("active", "bool"),
    ("email", "String"),
    ("created_at", "i64"),
    ("price_cents", "u32"),
    ("tags", "Vec<String>"),
    ("score", "f64"),
    ("owner_id", "Option<u64>"),
    ("quantity", "u32"),
]

TS_FIELDS = [
    ("id", "number"),
    ("name", "string"),
    ("active", "boolean"),
    ("email", "string"),
    ("price", "number"),
    ("tags", "string[]"),
]

DART_FIELDS = [
    ("title", "String"),
    ("subtitle", "String"),
    ("count", "int"),
    ("price", "double"),
    ("enabled", "bool"),
]

ICONS = ["info_outline", "star", "shopping_cart", "person", "settings", "book", "alarm"]

PREFIXES = [
    "",
    "请提供可直接使用的实现，并包含必要类型：\n",
    "只给出代码，不要多余解释：\n",
    "按惯用写法实现：\n",
]


def snake(name: str) -> str:
    out = []
    for index, char in enumerate(name):
        if char.isupper() and index:
            out.append("_")
        out.append(char.lower())
    return "".join(out)


def camel_lower(name: str) -> str:
    return name[0].lower() + name[1:]


def rust_struct(rng: random.Random):
    entity, label = rng.choice(list(ENTITIES.items()))
    fields = [RUST_FIELDS[0]] + rng.sample(RUST_FIELDS[1:], rng.randint(2, 4))
    derives = ["Debug", "Clone", "PartialEq", "Serialize", "Deserialize"]
    names = "、".join(name for name, _ in fields)
    instruction = f"用 Rust 定义一个表示{label}的结构体 {entity}，包含 {names} 字段，并派生常用序列化相关 trait。"
    body = "\n".join(f"    pub {name}: {kind}," for name, kind in fields)
    code = (
        "use serde::{Deserialize, Serialize};\n\n"
        f"#[derive({', '.join(derives)})]\n"
        f"pub struct {entity} {{\n{body}\n}}"
    )
    return instruction, "rust", code


def rust_http_get(rng: random.Random):
    entity, label = rng.choice(list(ENTITIES.items()))
    if rng.random() < 0.5:
        function = rng.choice(["get_text", "fetch_text", "download_text"])
        instruction = f"用 Rust 编写一个异步 HTTP GET 函数 {function}，读取响应文本并处理错误。"
        code = (
            "use reqwest::Error;\n\n"
            f"pub async fn {function}(url: &str) -> Result<String, Error> {{\n"
            "    let response = reqwest::get(url).await?.error_for_status()?;\n"
            "    response.text().await\n"
            "}"
        )
    else:
        function = f"fetch_{snake(entity)}"
        instruction = f"用 Rust 编写异步函数 {function}，GET 请求 JSON 并反序列化成{label}结构体 {entity}，处理 HTTP 错误。"
        code = (
            "use serde::Deserialize;\n\n"
            "#[derive(Debug, Deserialize)]\n"
            f"pub struct {entity} {{\n    pub id: u64,\n    pub name: String,\n}}\n\n"
            f"pub async fn {function}(url: &str) -> Result<{entity}, reqwest::Error> {{\n"
            "    reqwest::get(url)\n"
            "        .await?\n"
            "        .error_for_status()?\n"
            f"        .json::<{entity}>()\n"
            "        .await\n"
            "}"
        )
    return instruction, "rust", code


def rust_dedupe(rng: random.Random):
    kind, label = rng.choice(
        [("String", "字符串"), ("u32", "u32 整数"), ("i64", "i64 整数"), ("char", "字符")]
    )
    function = rng.choice(["unique", "dedupe", "unique_values"]) + "_" + snake(kind).replace("string", "strings")
    instruction = f"用 Rust 实现函数 {function}，对 {label} 向量去重并保持原有顺序。"
    inserted = "value.clone()" if kind == "String" else "*value"
    code = (
        "use std::collections::HashSet;\n\n"
        f"pub fn {function}(values: Vec<{kind}>) -> Vec<{kind}> {{\n"
        "    let mut seen = HashSet::new();\n"
        "    values\n"
        "        .into_iter()\n"
        f"        .filter(|value| seen.insert({inserted}))\n"
        "        .collect()\n"
        "}"
    )
    return instruction, "rust", code


def rust_enum(rng: random.Random):
    name, variants, label = rng.choice(
        [
            ("Status", ["Pending", "Running", "Done", "Failed"], "任务状态"),
            ("Level", ["Debug", "Info", "Warn", "Error"], "日志级别"),
            ("Shape", ["Circle", "Square", "Triangle"], "图形"),
            ("Payment", ["Cash", "Card", "Transfer"], "支付方式"),
        ]
    )
    variants = variants[: rng.randint(2, len(variants))]
    instruction = f"用 Rust 定义{label}枚举 {name}（{', '.join(variants)}），并实现返回小写名称的 as_str 方法。"
    arms = "\n".join(f"            {name}::{variant} => \"{variant.lower()}\"," for variant in variants)
    code = (
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
        f"pub enum {name} {{\n" + "\n".join(f"    {variant}," for variant in variants) + "\n}\n\n"
        f"impl {name} {{\n"
        "    pub fn as_str(self) -> &'static str {\n"
        "        match self {\n"
        f"{arms}\n"
        "        }\n"
        "    }\n"
        "}"
    )
    return instruction, "rust", code


def react_button(rng: random.Random):
    component = rng.choice(["Button", "ActionButton", "SubmitButton", "IconButton"])
    extra = rng.sample(["variant", "size", "loading"], rng.randint(0, 2))
    instruction = (
        f"创建一个 React + TypeScript 按钮组件 {component}，接收 label、disabled"
        + ("、" + "、".join(extra) if extra else "")
        + " 属性。"
    )
    prop_types = {
        "variant": "  variant?: 'primary' | 'secondary';",
        "size": "  size?: 'small' | 'medium' | 'large';",
        "loading": "  loading?: boolean;",
    }
    defaults = {"variant": "variant = 'primary'", "size": "size = 'medium'", "loading": "loading = false"}
    props = ["label", "disabled = false", *[defaults[name] for name in extra], "onClick"]
    disabled_expr = "disabled || loading" if "loading" in extra else "disabled"
    attrs = "".join(f" data-{name}={{{name}}}" for name in extra if name != "loading")
    code = (
        f"type {component}Props = {{\n  label: string;\n  disabled?: boolean;\n"
        + "".join(prop_types[name] + "\n" for name in extra)
        + "  onClick?: () => void;\n};\n\n"
        f"export function {component}({{ {', '.join(props)} }}: {component}Props) {{\n"
        f"  return <button type=\"button\" disabled={{{disabled_expr}}}{attrs} onClick={{onClick}}>"
        + ("{loading ? '…' : label}" if "loading" in extra else "{label}")
        + "</button>;\n}"
    )
    return instruction, "react-typescript", code


def react_counter(rng: random.Random):
    component = rng.choice(["Counter", "StepCounter", "ClickCounter"])
    step = rng.choice([1, 2, 5, 10])
    initial = rng.choice([0, 1, 10])
    instruction = f"编写一个 React 状态计数器组件 {component}，初始值 {initial}，每次增加 {step}，并支持重置。"
    code = (
        "import { useState } from 'react';\n\n"
        f"export function {component}() {{\n"
        f"  const [count, setCount] = useState({initial});\n"
        "  return (\n"
        "    <main>\n"
        "      <output>{count}</output>\n"
        f"      <button onClick={{() => setCount(value => value + {step})}}>增加</button>\n"
        f"      <button onClick={{() => setCount({initial})}}>重置</button>\n"
        "    </main>\n"
        "  );\n"
        "}"
    )
    return instruction, "react-typescript", code


def react_list(rng: random.Random):
    entity, label = rng.choice(list(ENTITIES.items()))
    fields = [TS_FIELDS[0], TS_FIELDS[1]] + rng.sample(TS_FIELDS[2:], rng.randint(0, 2))
    endpoint = f"/api/{snake(entity)}s"
    component = f"{entity}List"
    instruction = f"实现一个带加载、成功和错误状态的 React 异步{label}列表组件 {component}，数据来自 {endpoint}。"
    type_body = "\n".join(f"  {name}: {kind};" for name, kind in fields)
    code = (
        "import { useEffect, useState } from 'react';\n\n"
        f"type {entity} = {{\n{type_body}\n}};\n\n"
        f"export function {component}() {{\n"
        f"  const [items, setItems] = useState<{entity}[] | null>(null);\n"
        "  const [error, setError] = useState<string | null>(null);\n\n"
        "  useEffect(() => {\n"
        f"    fetch('{endpoint}')\n"
        "      .then(response => {\n"
        "        if (!response.ok) throw new Error(`请求失败: ${response.status}`);\n"
        f"        return response.json() as Promise<{entity}[]>;\n"
        "      })\n"
        "      .then(setItems)\n"
        "      .catch((cause: Error) => setError(cause.message));\n"
        "  }, []);\n\n"
        "  if (error) return <p role=\"alert\">{error}</p>;\n"
        "  if (items === null) return <p>加载中…</p>;\n"
        "  return <ul>{items.map(item => <li key={item.id}>{item.name}</li>)}</ul>;\n"
        "}"
    )
    return instruction, "react-typescript", code


def flutter_card(rng: random.Random):
    entity, label = rng.choice(list(ENTITIES.items()))
    widget = f"{entity}Card"
    icon = rng.choice(ICONS)
    extra = rng.sample(DART_FIELDS[2:], rng.randint(0, 1))
    fields = DART_FIELDS[:2] + extra
    names = "、".join(name for name, _ in fields)
    instruction = f"用 Flutter 创建一个{label}卡片组件 {widget}，显示 {names} 和 {icon} 图标。"
    ctor = ", ".join(f"required this.{name}" for name, _ in fields)
    decls = "\n".join(f"  final {kind} {name};" for name, kind in fields)
    trailing = ""
    if extra:
        name = extra[0][0]
        trailing = f"\n        trailing: Text('${name}'),"
    code = (
        "import 'package:flutter/material.dart';\n\n"
        f"class {widget} extends StatelessWidget {{\n"
        f"  const {widget}({{super.key, {ctor}}});\n\n"
        f"{decls}\n\n"
        "  @override\n"
        "  Widget build(BuildContext context) {\n"
        "    return Card(\n"
        "      child: ListTile(\n"
        f"        leading: const Icon(Icons.{icon}),\n"
        "        title: Text(title),\n"
        f"        subtitle: Text(subtitle),{trailing}\n"
        "      ),\n"
        "    );\n"
        "  }\n"
        "}"
    )
    return instruction, "flutter-dart", code


def flutter_counter(rng: random.Random):
    page = rng.choice(["CounterPage", "TallyPage", "ScorePage"])
    step = rng.choice([1, 2, 5])
    icon = rng.choice(["add", "plus_one", "exposure_plus_1"])
    instruction = f"编写一个 Flutter 计数器 StatefulWidget {page}，每次点击增加 {step}，按钮使用 {icon} 图标。"
    increment = "count++" if step == 1 else f"count += {step}"
    code = (
        "import 'package:flutter/material.dart';\n\n"
        f"class {page} extends StatefulWidget {{\n"
        f"  const {page}({{super.key}});\n\n"
        "  @override\n"
        f"  State<{page}> createState() => _{page}State();\n"
        "}\n\n"
        f"class _{page}State extends State<{page}> {{\n"
        "  int count = 0;\n\n"
        "  @override\n"
        "  Widget build(BuildContext context) {\n"
        "    return Scaffold(\n"
        "      body: Center(child: Text('$count')),\n"
        "      floatingActionButton: FloatingActionButton(\n"
        f"        onPressed: () => setState(() => {increment}),\n"
        f"        child: const Icon(Icons.{icon}),\n"
        "      ),\n"
        "    );\n"
        "  }\n"
        "}"
    )
    return instruction, "flutter-dart", code


GENERATORS = [
    rust_struct,
    rust_http_get,
    rust_dedupe,
    rust_enum,
    react_button,
    react_counter,
    react_list,
    flutter_card,
    flutter_counter,
]


def generate_rows(samples: int, seed: int, max_attempts_factor: int = 20) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    seen = set()
    attempts = 0
    while len(rows) < samples and attempts < samples * max_attempts_factor:
        attempts += 1
        instruction, language, code = rng.choice(GENERATORS)(rng)
        instruction = rng.choice(PREFIXES) + instruction
        key = (instruction, code)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"instruction": instruction, "language": language, "code": code})
    return rows


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out by *code body*, so no validation answer appears in training."""
    bodies = sorted({row["code"] for row in rows})
    random.Random(seed + 1).shuffle(bodies)
    val_bodies = set(bodies[: max(1, int(len(bodies) * val_ratio))]) if val_ratio > 0 else set()
    train = [row for row in rows if row["code"] not in val_bodies]
    val = [row for row in rows if row["code"] in val_bodies]
    return train, val


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as target:
        # csv defaults to "\r\n" record terminators while code fields contain "\n":
        # mixed line endings produce noisy diffs, so use "\n" throughout.
        writer = csv.DictWriter(
            target, fieldnames=["instruction", "language", "code"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/code_train.csv"))
    parser.add_argument("--val-output", type=Path, default=Path("data/code_val.csv"))
    parser.add_argument("--samples", type=int, default=600, help="number of unique rows to generate")
    parser.add_argument("--copies", type=int, default=None, help=argparse.SUPPRESS)  # legacy alias
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = args.copies if args.copies is not None else args.samples
    rows = generate_rows(samples, args.seed)
    train, val = split_rows(rows, args.val_ratio, args.seed)
    write_csv(args.output, train)
    if val:
        write_csv(args.val_output, val)

    print(f"generated={args.output} rows={len(train)}")
    print(f"validation={args.val_output} rows={len(val)}")
    if len(rows) < samples:
        print(f"note: only {len(rows)} unique rows possible with current templates (asked {samples})")


if __name__ == "__main__":
    main()
