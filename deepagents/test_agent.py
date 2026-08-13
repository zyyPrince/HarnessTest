"""Deep Agent 简单测试脚本。

用法: python test_agent.py
"""

from agent_service import build_agent, run_ask


def main() -> None:
    agent = build_agent()

    cases = [
        "请用一句话介绍你自己。",
        "计算 17 * 23 等于多少，只输出答案。",
        "用三句话解释什么是 LangGraph。",
    ]

    print(f"模型: {agent.name}")
    for i, question in enumerate(cases, 1):
        print(f"\n[{i}] 问题: {question}")
        try:
            result = run_ask(agent, question)
            if result["tools"]:
                print(f"    [工具调用 {len(result['tools'])} 次]")
                for t in result["tools"]:
                    print(f"      {t['status']:>8}  {t['name']}  args={t['args']}")
            if result["timeline"]:
                print(f"    [时间线 {len(result['timeline'])} 事件]")
                for e in result["timeline"]:
                    print(f"      {e['ts']:>7}s  {e['type']:>8}  {e['detail']}")
            print(f"    回答: {result['answer']}")
        except Exception as exc:  # noqa: BLE001
            print(f"    错误: {exc}")


if __name__ == "__main__":
    main()
