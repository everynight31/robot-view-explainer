# robot-view-explainer
机器人视角科普短片，演示激光扫描、障碍建图与路径规划。

将含固定俯视地图和机器人运动轨迹的录屏转为中文三维科普短片。默认生成 34 秒竖屏视频，依次展示机器人、模拟扫描、建图、障碍膨胀、距离场和路径回放，同时导出轨迹与 A* 对照数据。

## 在 Codex 中使用

将仓库放到项目的 `.agents/skills/robot-view-explainer/` 下，上传导航录屏，然后调用：

> 用 $robot-view-explainer 把这段导航录屏做成三维竖屏短片，展示机器人实走的路径，并和 A* 对照。

## 直接运行

在仓库目录使用 Python 3.10 或更高版本：

```sh
python -m pip install -r requirements.txt
python scripts/explain_video.py "导航录屏.mp4" --output "机器人眼里的路.mp4"
```

输入裁剪、静态路线、配音和横屏分析的用法见 [SKILL.md](SKILL.md)。
