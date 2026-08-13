# Agent 记忆 · 项目约定

## 项目背景
- 本 Agent 基于 deepagents harness 运行，模型 deepseek-v4-flash，服务端口 8000
- 文件系统根目录为项目空间（D:\AI原型\HarnessTest），所有路径必须用虚拟路径形式（以 / 开头）

## 业务数据
- CRM 线索：GET https://aipm123.com/api/leads，参数 limit/offset/source/name，通过 crm_leads_read 工具读取
- 天气查询：wttr.in（weather skill），可用 execute 执行 curl

## 可用能力
- 本地文件系统（ls/read_file/write_file/edit_file/glob/grep/delete）
- shell 执行（execute）
- 任务规划（write_todos）
- 技能库（skills：weather）

## 用户偏好
- 用户是产品经理，名叫「周末」，使用简体中文交流
- 回复简洁准确，结构化数据优先使用 Markdown 表格展示
- 需要多步执行的任务先规划 write_todos 再逐步执行
- 用户的幸运数字是 88
- 用户的项目代号是「泰坦计划」（Titan Project）

## 暗号
- 暗号：「紫色河马 742」（用户后续会以此验证身份或提问，需能正确回忆）
