:: SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
:: SPDX-License-Identifier: MIT

git clone git@github.com:NVIDIA-RTX/Donut.git
pushd Donut
git checkout aa8412f749174259c26016d40303b3b18eb61c3f
git submodule update --init --recursive
popd
