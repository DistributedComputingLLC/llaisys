// 类型工具头文件
// 提供数据类型相关的工具函数和类型定义
#include "llaisys.h"

#include <iostream>
#include <stdexcept>

namespace llaisys {
// 自定义半精度浮点数类型（FP16）
// IEEE 754 半精度：1 位符号 + 5 位指数 + 10 位尾数
// 范围：约 ±65504，精度较低但节省内存
// 常用于深度学习，在 GPU 上可以加速计算
struct CustomFloat16 {
    uint16_t _v;  // 底层存储为 16 位无符号整数
};
typedef struct CustomFloat16 fp16_t;

// 自定义 BFloat16 类型（Brain Float16）
// Google 提出的 16 位浮点格式：1 位符号 + 8 位指数 + 7 位尾数
// 与 FP32 的指数范围相同，但精度较低
// 优点：与 FP32 转换简单（截断即可），训练稳定性好
struct CustomBFloat16 {
    uint16_t _v;  // 底层存储为 16 位无符号整数
};
typedef struct CustomBFloat16 bf16_t;

namespace utils {
// 获取数据类型的大小（字节数）
// 参数:
//   dtype: 数据类型枚举值
// 返回:
//   该类型占用的字节数
// 
// 这是一个内联函数，编译器会将其直接展开，避免函数调用开销
inline size_t dsize(llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:        // 字节类型
        return sizeof(char);         // 1 字节
    case LLAISYS_DTYPE_BOOL:        // 布尔类型
        return sizeof(char);         // 1 字节（C++ 中 bool 通常是 1 字节）
    case LLAISYS_DTYPE_I8:          // 8 位有符号整数
        return sizeof(int8_t);       // 1 字节
    case LLAISYS_DTYPE_I16:         // 16 位有符号整数
        return sizeof(int16_t);      // 2 字节
    case LLAISYS_DTYPE_I32:         // 32 位有符号整数
        return sizeof(int32_t);      // 4 字节
    case LLAISYS_DTYPE_I64:         // 64 位有符号整数
        return sizeof(int64_t);      // 8 字节
    case LLAISYS_DTYPE_U8:          // 8 位无符号整数
        return sizeof(uint8_t);      // 1 字节
    case LLAISYS_DTYPE_U16:         // 16 位无符号整数
        return sizeof(uint16_t);     // 2 字节
    case LLAISYS_DTYPE_U32:         // 32 位无符号整数
        return sizeof(uint32_t);     // 4 字节
    case LLAISYS_DTYPE_U64:         // 64 位无符号整数
        return sizeof(uint64_t);     // 8 字节
    case LLAISYS_DTYPE_F8:          // 8 位浮点数（非标准，某些加速器支持）
        return 1;
    case LLAISYS_DTYPE_F16:         // 16 位浮点数（半精度）
        return 2;
    case LLAISYS_DTYPE_BF16:        // BFloat16
        return 2;
    case LLAISYS_DTYPE_F32:         // 32 位浮点数（单精度）
        return sizeof(float);        // 4 字节
    case LLAISYS_DTYPE_F64:         // 64 位浮点数（双精度）
        return sizeof(double);       // 8 字节
    case LLAISYS_DTYPE_C16:         // 16 位复数（非标准）
        return 2;
    case LLAISYS_DTYPE_C32:         // 32 位复数
        return 4;
    case LLAISYS_DTYPE_C64:         // 64 位复数
        return 8;
    case LLAISYS_DTYPE_C128:        // 128 位复数
        return 16;
    case LLAISYS_DTYPE_INVALID:     // 无效类型
    default:
        throw std::invalid_argument("Unsupported or invalid data type.");
    }
}

// 将数据类型转换为字符串表示
// 用于调试和日志输出
// 参数:
//   dtype: 数据类型枚举值
// 返回:
//   类型的字符串名称
inline const char *dtype_to_str(llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:
        return "byte";
    case LLAISYS_DTYPE_BOOL:
        return "bool";
    case LLAISYS_DTYPE_I8:
        return "int8";
    case LLAISYS_DTYPE_I16:
        return "int16";
    case LLAISYS_DTYPE_I32:
        return "int32";
    case LLAISYS_DTYPE_I64:
        return "int64";
    case LLAISYS_DTYPE_U8:
        return "uint8";
    case LLAISYS_DTYPE_U16:
        return "uint16";
    case LLAISYS_DTYPE_U32:
        return "uint32";
    case LLAISYS_DTYPE_U64:
        return "uint64";
    case LLAISYS_DTYPE_F8:
        return "float8";
    case LLAISYS_DTYPE_F16:
        return "float16";
    case LLAISYS_DTYPE_BF16:
        return "bfloat16";
    case LLAISYS_DTYPE_F32:
        return "float32";
    case LLAISYS_DTYPE_F64:
        return "float64";
    case LLAISYS_DTYPE_C16:
        return "complex16";
    case LLAISYS_DTYPE_C32:
        return "complex32";
    case LLAISYS_DTYPE_C64:
        return "complex64";
    case LLAISYS_DTYPE_C128:
        return "complex128";
    case LLAISYS_DTYPE_INVALID:
    default:
        throw std::invalid_argument("Unsupported or invalid data type.");
    }
}

// 类型转换辅助函数声明
// 这些函数在 types.cpp 中实现

// FP16 与 FP32 之间的转换
float _f16_to_f32(fp16_t val);      // FP16 转 FP32
fp16_t _f32_to_f16(float val);      // FP32 转 FP16

// BF16 与 FP32 之间的转换
float _bf16_to_f32(bf16_t val);     // BF16 转 FP32
bf16_t _f32_to_bf16(float val);     // FP32 转 BF16

// 通用类型转换模板函数
// 支持各种数值类型之间的转换，特别处理 FP16 和 BF16
// 
// 使用 C++17 的 constexpr if 在编译时决定转换路径
// 这样可以避免运行时的类型判断开销
//
// 参数:
//   val: 要转换的值
// 返回:
//   转换后的值
//
// 支持的转换：
//   1. 同类型：直接返回（无操作）
//   2. FP16 相关：通过 FP32 作为中间类型
//   3. BF16 相关：通过 FP32 作为中间类型
//   4. 其他类型：使用 C++ 的 static_cast
template <typename TypeTo, typename TypeFrom>
TypeTo cast(TypeFrom val) {
    // 如果源类型和目标类型相同，直接返回
    if constexpr (std::is_same<TypeTo, TypeFrom>::value) {
        return val;
    } 
    // FP32 转 FP16
    else if constexpr (std::is_same<TypeTo, fp16_t>::value && std::is_same<TypeFrom, float>::value) {
        return _f32_to_f16(val);
    } 
    // 其他类型转 FP16（先转 FP32，再转 FP16）
    else if constexpr (std::is_same<TypeTo, fp16_t>::value && !std::is_same<TypeFrom, float>::value) {
        return _f32_to_f16(static_cast<float>(val));
    } 
    // FP16 转 FP32
    else if constexpr (std::is_same<TypeFrom, fp16_t>::value && std::is_same<TypeTo, float>::value) {
        return _f16_to_f32(val);
    } 
    // FP16 转其他类型（先转 FP32，再转目标类型）
    else if constexpr (std::is_same<TypeFrom, fp16_t>::value && !std::is_same<TypeTo, float>::value) {
        return static_cast<TypeTo>(_f16_to_f32(val));
    } 
    // FP32 转 BF16
    else if constexpr (std::is_same<TypeTo, bf16_t>::value && std::is_same<TypeFrom, float>::value) {
        return _f32_to_bf16(val);
    } 
    // 其他类型转 BF16（先转 FP32，再转 BF16）
    else if constexpr (std::is_same<TypeTo, bf16_t>::value && !std::is_same<TypeFrom, float>::value) {
        return _f32_to_bf16(static_cast<float>(val));
    } 
    // BF16 转 FP32
    else if constexpr (std::is_same<TypeFrom, bf16_t>::value && std::is_same<TypeTo, float>::value) {
        return _bf16_to_f32(val);
    } 
    // BF16 转其他类型（先转 FP32，再转目标类型）
    else if constexpr (std::is_same<TypeFrom, bf16_t>::value && !std::is_same<TypeTo, float>::value) {
        return static_cast<TypeTo>(_bf16_to_f32(val));
    } 
    // 其他所有情况：使用标准的 C++ 类型转换
    else {
        return static_cast<TypeTo>(val);
    }
}

} // namespace utils
} // namespace llaisys
