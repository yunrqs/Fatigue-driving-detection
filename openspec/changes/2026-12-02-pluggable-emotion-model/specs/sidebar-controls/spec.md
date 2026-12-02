# sidebar-controls Specification Delta

## ADDED Requirements

### Requirement: 高级选项内提供模型切换入口

侧边栏「工具」组的「高级选项」展开区 SHALL 提供一个「模型切换」按钮，
样式与同组 `side-button` 一致，点击后打开模型切换弹窗。

#### Scenario: 高级选项开启时可见

- **WHEN** 用户开启「高级选项」开关
- **THEN** 展开区内出现「模型切换」按钮，与「摄像头画面」「数据面板」并列

#### Scenario: 高级选项关闭时隐藏

- **WHEN** 用户关闭「高级选项」开关
- **THEN** 「模型切换」按钮随展开区一起隐藏，既有控件布局不变
