config file

### DLF_SLE 文本引导的可靠性感知门控

在训练和测试入口中选择 `model_name='DLF_SLE'`，并在 `config/config.json` 的
`DLF_SLE.commonParams` 下设置 `use_sle: true` 和 `use_reliability_gate: true`。
门控默认关闭。关闭 SLE 时此开关无效，`use_mine_loss` 独立控制互信息损失。

每层分别对输入文本和目标模态（音频或视觉）做时间平均池化，得到 t 和 m。
在 feature 门控的 softmax 前加入 `α · Linear([t, m, t * m, |t - m|])`。
每层、每个目标模态独立学习投影和标量 α，α 初始为 0。
训练与评估应使用相同的开关设置，旧权重不含门控参数。
