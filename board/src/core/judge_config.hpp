// 判定参数配置：解析与校验 configs/dms.conf
//
// 输入：文本流，每行 "key = value"，# 后为注释。
// 输出：填充 JudgeParams；未知项记入 warnings，错误写入 error。
// 只依赖标准库，可在宿主单元测试中直接调用。

#ifndef DMS_JUDGE_CONFIG_HPP
#define DMS_JUDGE_CONFIG_HPP

#include <istream>
#include <string>
#include <vector>

#include "geo_judge.hpp"

namespace dms {

// 解析并校验配置；语法错误、非法数值或参数矛盾时返回 false。
// 没有配置项时 loaded=false，p 保持原值。
bool parse_judge_params(std::istream& in, JudgeParams& p, bool& loaded,
                        std::vector<std::string>& warnings, std::string& error);

// 检查参数范围与相互关系；失败返回 false，error 指明具体配置项。
bool validate_judge_params(const JudgeParams& p, std::string& error);

}  // namespace dms

#endif  // DMS_JUDGE_CONFIG_HPP