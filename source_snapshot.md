# 代码来源

日期：2026-11-26。

本项目从本机 `%USERPROFILE%\Desktop\codex_\YoloWebAgentStarter` 工作区选择性抽取数据集管理、标注画布、几何工具及数据交换逻辑。

抽取时源 HEAD 为 `a593533`。采用源工作区现有的 AnnotationCanvas.tsx 八方向手柄与自由宽高缩放改动。源项目其他未提交文件不纳入本项目业务代码。

本应用独立运行，不读取源项目数据库，不依赖源项目启动。保留 LICENSE、NOTICE、THIRD_PARTY_NOTICES.md；原 NOTICE 的来源说明一并保留。

任务定制：煤流全帧异物复核、0.5L 历史成果迁移、R=max(2.5D,200px) 邻域精标、同图 OBB 与多边形、忽略区域、复核版本及共享图像资产。
