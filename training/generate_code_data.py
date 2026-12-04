import argparse
import csv
import random
from pathlib import Path


RUST_TASKS = [
    (
        "用 Rust 定义一个表示用户的结构体，包含 id、name 和 active 字段，并派生常用序列化相关 trait。",
        "rust",
        "use serde::{Deserialize, Serialize};\n\n#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]\npub struct User {\n    pub id: u64,\n    pub name: String,\n    pub active: bool,\n}",
    ),
    (
        "用 Rust 编写一个异步 HTTP GET 请求示例，读取响应文本并处理错误。",
        "rust",
        "use reqwest::Error;\n\npub async fn get_text(url: &str) -> Result<String, Error> {\n    let response = reqwest::get(url).await?;\n    Ok(response.text().await?)\n}",
    ),
    (
        "用 Rust 实现一个不重复的字符串向量去重函数。",
        "rust",
        "use std::collections::HashSet;\n\npub fn unique_strings(values: Vec<String>) -> Vec<String> {\n    let mut seen = HashSet::new();\n    values\n        .into_iter()\n        .filter(|value| seen.insert(value.clone()))\n        .collect()\n}",
    ),
]

REACT_TASKS = [
    (
        "创建一个 React + TypeScript 按钮组件，接收 label 和 disabled 属性。",
        "react-typescript",
        "type ButtonProps = {\n  label: string;\n  disabled?: boolean;\n  onClick?: () => void;\n};\n\nexport function Button({ label, disabled = false, onClick }: ButtonProps) {\n  return <button type=\"button\" disabled={disabled} onClick={onClick}>{label}</button>;\n}",
    ),
    (
        "编写一个 React 状态计数器组件，包含增加和重置操作。",
        "react-typescript",
        "import { useState } from 'react';\n\nexport function Counter() {\n  const [count, setCount] = useState(0);\n  return (\n    <main>\n      <output>{count}</output>\n      <button onClick={() => setCount(value => value + 1)}>增加</button>\n      <button onClick={() => setCount(0)}>重置</button>\n    </main>\n  );\n}",
    ),
    (
        "实现一个带加载、成功和错误状态的异步数据列表组件。",
        "react-typescript",
        "import { useEffect, useState } from 'react';\n\nexport function DataList() {\n  const [items, setItems] = useState<string[]>([]);\n  const [error, setError] = useState<string | null>(null);\n\n  useEffect(() => {\n    fetch('/api/items')\n      .then(response => {\n        if (!response.ok) throw new Error('请求失败');\n        return response.json();\n      })\n      .then(setItems)\n      .catch((cause: Error) => setError(cause.message));\n  }, []);\n\n  if (error) return <p role=\"alert\">{error}</p>;\n  return <ul>{items.map(item => <li key={item}>{item}</li>)}</ul>;\n}",
    ),
]

FLUTTER_TASKS = [
    (
        "用 Flutter 创建一个显示标题、副标题和图标的卡片组件。",
        "flutter-dart",
        "import 'package:flutter/material.dart';\n\nclass InfoCard extends StatelessWidget {\n  const InfoCard({super.key, required this.title, required this.subtitle});\n\n  final String title;\n  final String subtitle;\n\n  @override\n  Widget build(BuildContext context) {\n    return Card(\n      child: ListTile(\n        leading: const Icon(Icons.info_outline),\n        title: Text(title),\n        subtitle: Text(subtitle),\n      ),\n    );\n  }\n}",
    ),
    (
        "编写一个 Flutter 计数器 StatefulWidget。",
        "flutter-dart",
        "import 'package:flutter/material.dart';\n\nclass CounterPage extends StatefulWidget {\n  const CounterPage({super.key});\n\n  @override\n  State<CounterPage> createState() => _CounterPageState();\n}\n\nclass _CounterPageState extends State<CounterPage> {\n  int count = 0;\n\n  @override\n  Widget build(BuildContext context) {\n    return Scaffold(\n      body: Center(child: Text('$count')),\n      floatingActionButton: FloatingActionButton(\n        onPressed: () => setState(() => count++),\n        child: const Icon(Icons.add),\n      ),\n    );\n  }\n}",
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/code_train.csv"))
    parser.add_argument("--copies", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    templates = RUST_TASKS + REACT_TASKS + FLUTTER_TASKS
    rows = []

    for index in range(args.copies):
        instruction, language, code = random.choice(templates)
        prefix = f"{instruction}\n"
        if index % 3 == 0:
            prefix = "请提供可直接使用的实现，并包含必要类型：\n" + prefix

        rows.append({
            "instruction": prefix,
            "language": language,
            "code": code,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=["instruction", "language", "code"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"generated={args.output}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
