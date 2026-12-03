# third_party/rknn

`include/rknn_api.h` 为 Rockchip RKNN Runtime 的公开头文件，随 librknnrt 2.5.0 发布，
仅用于编译期声明，版权归 Rockchip 所有。

- 来源：RKNN Toolkit2 / librknnrt 2.5.0
- 板端运行库：`/usr/lib/librknnrt.so`（不在本仓库内）

若升级 librknnrt，请同步替换此头文件，否则结构体布局可能与运行库不一致。
