// C API 包装层：神经网络算子（Operations）
// 这个文件提供了所有神经网络算子的 C 接口
// 包括基础运算、归一化、注意力机制等
#include "llaisys/ops.h"

#include "llaisys_tensor.hpp"

#include "../ops/add/op.hpp"
#include "../ops/argmax/op.hpp"
#include "../ops/embedding/op.hpp"
#include "../ops/linear/op.hpp"
#include "../ops/rearrange/op.hpp"
#include "../ops/rms_norm/op.hpp"
#include "../ops/rope/op.hpp"
#include "../ops/self_attention/op.hpp"
#include "../ops/swiglu/op.hpp"

__C {
    // 张量加法：c = a + b
    // 逐元素相加，要求 a 和 b 形状相同或可广播
    void llaisysAdd(llaisysTensor_t c, llaisysTensor_t a, llaisysTensor_t b) {
        llaisys::ops::add(c->tensor, a->tensor, b->tensor);
    }
    
    // 求最大值及其索引
    // 在指定维度上找到最大值和对应的索引
    // 参数:
    //   max_idx: 输出，最大值的索引
    //   max_val: 输出，最大值
    //   vals: 输入，要查找的张量
    void llaisysArgmax(llaisysTensor_t max_idx, llaisysTensor_t max_val, llaisysTensor_t vals) {
        llaisys::ops::argmax(max_idx->tensor, max_val->tensor, vals->tensor);
    }
    
    // 嵌入层（Embedding）
    // 根据索引从权重表中查找对应的向量
    // 常用于自然语言处理，将词 ID 转换为词向量
    // 参数:
    //   out: 输出张量，形状 [batch, seq_len, embedding_dim]
    //   index: 输入索引，形状 [batch, seq_len]
    //   weight: 嵌入权重表，形状 [vocab_size, embedding_dim]
    void llaisysEmbedding(llaisysTensor_t out, llaisysTensor_t index, llaisysTensor_t weight) {
        llaisys::ops::embedding(out->tensor, index->tensor, weight->tensor);
    }
    
    // 线性层（全连接层）：out = in * weight^T + bias
    // 这是神经网络中最基础的操作之一
    // 参数:
    //   out: 输出张量
    //   in: 输入张量
    //   weight: 权重矩阵（会被转置）
    //   bias: 偏置向量（可以为空）
    void llaisysLinear(llaisysTensor_t out, llaisysTensor_t in, llaisysTensor_t weight, llaisysTensor_t bias) {
        llaisys::ops::linear(out->tensor, in->tensor, weight->tensor, bias->tensor);
    }
    
    // 重排张量（Rearrange）
    // 用于改变张量的布局，例如将多头注意力的输出重新组合
    void llaisysRearrange(llaisysTensor_t out, llaisysTensor_t in) {
        llaisys::ops::rearrange(out->tensor, in->tensor);
    }
    
    // RMS 归一化（Root Mean Square Normalization）
    // 一种归一化技术，常用于 Transformer 模型（如 LLaMA）
    // 公式: out = in / sqrt(mean(in^2) + eps) * weight
    // 参数:
    //   out: 输出张量
    //   in: 输入张量
    //   weight: 缩放权重
    //   eps: 防止除零的小常数（epsilon）
    void llaisysRmsNorm(llaisysTensor_t out, llaisysTensor_t in, llaisysTensor_t weight, float eps) {
        llaisys::ops::rms_norm(out->tensor, in->tensor, weight->tensor, eps);
    }
    
    // 旋转位置编码（Rotary Position Embedding, RoPE）
    // 一种位置编码方式，通过旋转操作为序列添加位置信息
    // 常用于现代 Transformer 模型（如 LLaMA、GPT-NeoX）
    // 参数:
    //   out: 输出张量
    //   in: 输入张量
    //   pos_ids: 位置 ID
    //   theta: 旋转角度的基数（通常是 10000.0）
    void llaisysROPE(llaisysTensor_t out, llaisysTensor_t in, llaisysTensor_t pos_ids, float theta) {
        llaisys::ops::rope(out->tensor, in->tensor, pos_ids->tensor, theta);
    }
    
    // 自注意力机制（Self-Attention）
    // Transformer 的核心组件
    // 计算 Attention(Q, K, V) = softmax(Q * K^T / scale) * V
    // 参数:
    //   attn_val: 输出，注意力加权后的值
    //   q: Query 张量
    //   k: Key 张量
    //   v: Value 张量
    //   scale: 缩放因子（通常是 1/sqrt(head_dim)）
    void llaisysSelfAttention(llaisysTensor_t attn_val, llaisysTensor_t q, llaisysTensor_t k, llaisysTensor_t v, float scale) {
        llaisys::ops::self_attention(attn_val->tensor, q->tensor, k->tensor, v->tensor, scale);
    }
    
    // SwiGLU 激活函数
    // 一种门控激活函数，用于 FFN（前馈神经网络）
    // 公式: out = gate * SiLU(gate) * up
    // 其中 SiLU(x) = x * sigmoid(x)，也叫 Swish
    // 常用于现代大语言模型（如 LLaMA）
    // 参数:
    //   out: 输出张量
    //   gate: 门控张量
    //   up: 上投影张量
    void llaisysSwiGLU(llaisysTensor_t out, llaisysTensor_t gate, llaisysTensor_t up) {
        llaisys::ops::swiglu(out->tensor, gate->tensor, up->tensor);
    }
}
