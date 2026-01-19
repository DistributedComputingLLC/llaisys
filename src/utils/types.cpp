// 类型转换实现文件
// 实现 FP16 和 BF16 与 FP32 之间的转换
#include "types.hpp"

#include <cstring>

namespace llaisys::utils {
// FP16 转 FP32
// 将 IEEE 754 半精度浮点数转换为单精度浮点数
// 
// FP16 格式：1 位符号 + 5 位指数 + 10 位尾数
// FP32 格式：1 位符号 + 8 位指数 + 23 位尾数
//
// 参数:
//   val: FP16 值
// 返回:
//   对应的 FP32 值
float _f16_to_f32(fp16_t val) {
    uint16_t h = val._v;  // 获取 FP16 的位表示
    
    // 提取各个部分
    uint32_t sign = (h & 0x8000) << 16;      // 符号位：移到 FP32 的符号位位置
    int32_t exponent = (h >> 10) & 0x1F;     // 指数：FP16 的 5 位指数
    uint32_t mantissa = h & 0x3FF;           // 尾数：FP16 的 10 位尾数

    uint32_t f32;  // 用于构造 FP32 的位表示
    
    // 处理特殊值（无穷大和 NaN）
    if (exponent == 31) {  // FP16 的指数全为 1 表示特殊值
        if (mantissa != 0) {
            // NaN（非数字）：保留符号和尾数，设置 FP32 的 NaN 模式
            f32 = sign | 0x7F800000 | (mantissa << 13);
        } else {
            // 无穷大：只保留符号
            f32 = sign | 0x7F800000;
        }
    } 
    // 处理零和次正规数（subnormal numbers）
    else if (exponent == 0) {
        if (mantissa == 0) {
            // 零：只有符号位
            f32 = sign;
        } else {
            // 次正规数：需要规范化
            // FP16 的次正规数在 FP32 中可以表示为正规数
            exponent = -14;  // FP16 次正规数的隐含指数
            while ((mantissa & 0x400) == 0) {  // 找到第一个 1
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FF;  // 移除隐含的 1
            // 重新编码为 FP32
            f32 = sign | ((exponent + 127) << 23) | (mantissa << 13);
        }
    } 
    // 处理正规数
    else {
        // FP16 的指数偏移是 15，FP32 的指数偏移是 127
        // 所以需要加上差值 (127 - 15 = 112)
        // 尾数左移 13 位（FP32 的尾数比 FP16 多 13 位）
        f32 = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    // 将位表示转换为实际的 float 值
    // 使用 memcpy 是类型安全的方式（避免严格别名规则问题）
    float result;
    memcpy(&result, &f32, sizeof(result));
    return result;
}

// FP32 转 FP16
// 将单精度浮点数转换为半精度浮点数
// 可能会损失精度或导致溢出
//
// 参数:
//   val: FP32 值
// 返回:
//   对应的 FP16 值
fp16_t _f32_to_f16(float val) {
    uint32_t f32;
    memcpy(&f32, &val, sizeof(f32));                // 读取 float 的位表示
    
    // 提取各个部分
    uint16_t sign = (f32 >> 16) & 0x8000;           // 符号位
    int32_t exponent = ((f32 >> 23) & 0xFF) - 127;  // 指数（去偏移）
    uint32_t mantissa = f32 & 0x7FFFFF;             // 尾数（23 位）

    // 处理超出 FP16 范围的情况
    if (exponent >= 16) {  // 太大，无法表示
        // NaN（非数字）
        if (exponent == 128 && mantissa != 0) {
            return fp16_t{static_cast<uint16_t>(sign | 0x7E00)};
        }
        // 无穷大（或溢出）
        return fp16_t{static_cast<uint16_t>(sign | 0x7C00)};
    } 
    // 正规数范围
    else if (exponent >= -14) {
        // FP16 可以直接表示的正规数
        // 重新偏移指数（FP16 的偏移是 15）
        // 截断尾数到 10 位（右移 13 位）
        return fp16_t{(uint16_t)(sign | ((exponent + 15) << 10) | (mantissa >> 13))};
    } 
    // 次正规数范围
    else if (exponent >= -24) {
        // FP32 的正规数可以表示为 FP16 的次正规数
        mantissa |= 0x800000;  // 添加隐含的前导 1
        mantissa >>= (-14 - exponent);  // 调整尾数位置
        return fp16_t{(uint16_t)(sign | (mantissa >> 13))};
    } 
    // 下溢：太小，无法表示
    else {
        // 返回带符号的零
        return fp16_t{(uint16_t)sign};
    }
}

// BF16 转 FP32
// BF16 到 FP32 的转换非常简单
// BF16 只是 FP32 的截断版本（高 16 位），所以只需补零
//
// BF16 格式：1 位符号 + 8 位指数 + 7 位尾数
// FP32 格式：1 位符号 + 8 位指数 + 23 位尾数
// 注意：BF16 和 FP32 的指数部分完全相同！
//
// 参数:
//   val: BF16 值
// 返回:
//   对应的 FP32 值
float _bf16_to_f32(bf16_t val) {
    // 将 BF16 的 16 位左移到 FP32 的高 16 位
    // 低 16 位自动填充为 0
    uint32_t bits32 = static_cast<uint32_t>(val._v) << 16;

    // 将位表示转换为 float
    float out;
    std::memcpy(&out, &bits32, sizeof(out));
    return out;
}

// FP32 转 BF16
// 简单地截断 FP32 的低 16 位，但使用舍入以减少误差
//
// 参数:
//   val: FP32 值
// 返回:
//   对应的 BF16 值
bf16_t _f32_to_bf16(float val) {
    uint32_t bits32;
    std::memcpy(&bits32, &val, sizeof(bits32));

    // 舍入到最近的偶数（round to nearest even）
    // 这是 IEEE 754 的默认舍入模式
    // 0x00007FFF 是基础偏移
    // ((bits32 >> 16) & 1) 用于处理 tie-breaking（正好在中间的情况）
    const uint32_t rounding_bias = 0x00007FFF +     // 基础偏移
                                   ((bits32 >> 16) & 1);  // tie-breaking

    // 加上舍入偏移后，右移 16 位得到 BF16
    uint16_t bf16_bits = static_cast<uint16_t>((bits32 + rounding_bias) >> 16);

    return bf16_t{bf16_bits};
}
} // namespace llaisys::utils
