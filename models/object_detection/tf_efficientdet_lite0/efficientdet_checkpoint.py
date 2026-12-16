"""Trusted checkpoint identities for effdet c6dff775 Model profiles.

Package-owned pins, independent of saved contracts. Shipped unchanged with the
EfficientDet exporter so generation and execution use the same trust anchor.
"""

CHECKPOINTS = {
    "cspdarkdet53m": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/cspdarkdet53m-79062b2d.pth",
        "79062b2d66f1845157443d4fceea0846647adb1ebcb7e86e91b3bd2e56f31596",
    ),
    "cspresdet50": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/cspresdet50b-386da277.pth",
        "386da277106dba798da3128dddb68e583fa24f2f3db0ea1844164d6c6d961bdc",
    ),
    "cspresdext50pan": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/cspresdext50pan-92fdd094.pth",
        "92fdd09425549dd11c3000486b9ce2dec6830c592347e9623688d9666fb72ef3",
    ),
    "efficientdet_d0": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientdet_d0-f3276ba8.pth",
        "f3276ba8508bad684c75307f8e16661615243b556c17b086eca5aaafdef55c2e",
    ),
    "efficientdet_q0": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientdet_q0-bdf1bdb5.pth",
        "bdf1bdb5d9421f8fcef0d115f8b3560ad12c1c73687efdb124fe323f26cdbe35",
    ),
    "efficientdet_q1": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientdet_q1b-d0612140.pth",
        "d0612140cbb047b7d69651b86fc36077ebbb46d56683c35c567c50e0d4c39ffb",
    ),
    "efficientdet_q2": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientdet_q2-0f7564e5.pth",
        "0f7564e5d0dc5b5f86122c8dfab76276dd6a1150bebddec7eab2b19189957def",
    ),
    "efficientdetv2_ds": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientnetv2_rw_ds_agc-cf589293.pth",
        "cf589293652429d34a91340291bb66bea7a513448213f70afcb119228e44a94e",
    ),
    "efficientdetv2_dt": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/efficientdetv2_rw_dt_agc-ad8b8c96.pth",
        "ad8b8c96cac8270add1f56b97fe8a5504aa4a2f3241ef925090a07bf1efbdd3c",
    ),
    "resdet50": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/resdet50_416-08676892.pth",
        "086768924da7e60cdc8e09c41e51fa92d78f9010dc0fbb2853e9b634130e1bab",
    ),
    "tf_efficientdet_d0": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d0_34-f153e0cf.pth",
        "f153e0cfe3c987981ab2d02ce32c8a5fa0b4092bc97abcf95c887e2e05bd4003",
    ),
    "tf_efficientdet_d0_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d0_ap-d0cdbd0a.pth",
        "d0cdbd0a2e36c1bc05bf79257523ccd353eae9ad28b604f017c7fe246e9f0e2c",
    ),
    "tf_efficientdet_d1": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d1_40-a30f94af.pth",
        "a30f94afc3326a6ef7a61c1657baefe3ea7168139006fbf0fe41807260b885b8",
    ),
    "tf_efficientdet_d1_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d1_ap-7721d075.pth",
        "7721d075378bef6622217d9be86c14748d902813c96f83ffd1fe8c3f278d0e5d",
    ),
    "tf_efficientdet_d2": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d2_43-8107aa99.pth",
        "8107aa9988942c88b909158e14de3319870d64e75bacbe4806c3b84aa8c700e3",
    ),
    "tf_efficientdet_d2_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d2_ap-a2995c19.pth",
        "a2995c1938a911d6a6798e9c2caef5734d0216ccf75b56388000ec3cc65c0dbe",
    ),
    "tf_efficientdet_d3": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d3_47-0b525f35.pth",
        "0b525f352fea3c768fd1a3cc885f1016d24d1b99cf299e8861e784a4ec2f0eff",
    ),
    "tf_efficientdet_d3_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d3_ap-e4a2feab.pth",
        "e4a2feab0c1f19ab44834631bb4a9716068d7ab6cc6db56117cead5120148548",
    ),
    "tf_efficientdet_d4": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d4_49-f56376d9.pth",
        "f56376d93b7f0a5e75eb7d6a54ab6a767c230d4bcb2d44510392f53c781f40a0",
    ),
    "tf_efficientdet_d4_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d4_ap-f601a5fc.pth",
        "f601a5fc51a22d38f4380634b27f545c672c87ab54e69144e9184c2d66dabbde",
    ),
    "tf_efficientdet_d5": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d5_51-c79f9be6.pth",
        "c79f9be6d8875adb0f5eb1bdaa5ca4c0cf587f521d9895758018db06f6b28fab",
    ),
    "tf_efficientdet_d5_ap": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d5_ap-3673ae5d.pth",
        "3673ae5d3b0f48246681332ad41b0afafca845e715abf55362f7963fd7ec1cc3",
    ),
    "tf_efficientdet_d6": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d6_52-4eda3773.pth",
        "4eda3773bf68e60956c6deee93fa7701b99b34016bff1ae1dde1cc61c71fc781",
    ),
    "tf_efficientdet_d7": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d7_53-6d1d7a95.pth",
        "6d1d7a9578e647d25d5e017cdff9cf2f9fce91da6e940e7ef16c23a67fbb39c9",
    ),
    "tf_efficientdet_d7x": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_d7x-f390b87c.pth",
        "f390b87c11f826cce6442af9ff7026af405bd900d5dd191833d7a31621e86baf",
    ),
    "tf_efficientdet_lite0": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite0-dfacfc78.pth",
        "dfacfc78bef941781ac3f3e55d323c17d1dd266f885d9334570ad83fedb77757",
    ),
    "tf_efficientdet_lite1": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite1-6dc7ab30.pth",
        "6dc7ab301377b1dbab85e590ad21eb0005a8132b7ebeec2205c98aa08cc28cf0",
    ),
    "tf_efficientdet_lite2": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite2-86c5d55b.pth",
        "86c5d55b982e867abbe1fd19e89acf70b0b1932b21cf7850be77f5d97f04c4d4",
    ),
    "tf_efficientdet_lite3": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite3-506852cb.pth",
        "506852cb3a60d4989982e928dc14862438df1d5523dfc59c1a4eaaa75e8c2613",
    ),
    "tf_efficientdet_lite3x": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite3x-8404c57b.pth",
        "8404c57b18949d952e4ccb1fdd1e8b2ea2a6d4a35770ae4ce331c3adf2cf805e",
    ),
    "tf_efficientdet_lite4": (
        "https://github.com/rwightman/efficientdet-pytorch/releases/download/v0.1/tf_efficientdet_lite4-391ddabc.pth",
        "391ddabc8af9f27d0d1e745b172b462740fd99848e905540befeca384fd345a2",
    ),
}
