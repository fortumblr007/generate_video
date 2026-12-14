# Use specific version of nvidia cuda image
# FROM wlsdml1114/my-comfy-models:v1 as model_provider
ARG BASE_IMAGE=wlsdml1114/multitalk-base:1.8
FROM ${BASE_IMAGE} AS runtime

ARG WAN_HIGH_NOISE_MODEL_URI=hf://Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors
ARG WAN_LOW_NOISE_MODEL_URI=hf://Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors
ARG WAN_HIGH_NOISE_MODEL_SHA256=6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42
ARG WAN_LOW_NOISE_MODEL_SHA256=5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e
# Rebuild the large model layers instead of restoring the slow remote cache.
ARG MODEL_REFRESH=2026-12-13-1

RUN pip install --no-cache-dir -U "huggingface_hub[hf_transfer]" && \
    hf --help > /dev/null
ENV HF_HUB_ENABLE_HF_TRANSFER=1
RUN pip install runpod websocket-client

WORKDIR /

RUN git clone https://github.com/comfyanonymous/ComfyUI.git && \
    cd /ComfyUI && \
    pip install -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Comfy-Org/ComfyUI-Manager.git && \
    cd ComfyUI-Manager && \
    pip install -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/kijai/ComfyUI-KJNodes && \
    cd ComfyUI-KJNodes && \
    pip install -r requirements.txt

RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git && \
    cd ComfyUI-Frame-Interpolation && \
    git checkout 26545cc2dd95bc3d27f056016300673bdeee78f5

RUN cd /ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation && \
    python install.py
    
RUN cd /ComfyUI/custom_nodes && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite && \
    cd ComfyUI-VideoHelperSuite && \
    pip install -r requirements.txt

RUN hf download "hf://Comfy-Org/Wan_2.1_ComfyUI_repackaged/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" --local-dir /tmp/wan-text-encoder --force-download && \
    install -m 0644 /tmp/wan-text-encoder/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors /ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors && \
    rm -rf /tmp/wan-text-encoder
RUN hf download "hf://Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/vae/wan_2.1_vae.safetensors" --local-dir /tmp/wan-vae --force-download && \
    install -m 0644 /tmp/wan-vae/split_files/vae/wan_2.1_vae.safetensors /ComfyUI/models/vae/wan_2.1_vae.safetensors && \
    rm -rf /tmp/wan-vae
RUN echo "Wan model refresh: ${MODEL_REFRESH}" && \
    hf download "${WAN_LOW_NOISE_MODEL_URI}" --local-dir /tmp/wan-low --force-download && \
    install -m 0644 /tmp/wan-low/split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors /ComfyUI/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors && \
    echo "${WAN_LOW_NOISE_MODEL_SHA256}  /ComfyUI/models/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors" | sha256sum -c - && \
    rm -rf /tmp/wan-low
RUN hf download "hf://Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" --local-dir /tmp/wan-high-lora --force-download && \
    install -m 0644 /tmp/wan-high-lora/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors /ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors && \
    rm -rf /tmp/wan-high-lora
RUN hf download "hf://Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" --local-dir /tmp/wan-low-lora --force-download && \
    install -m 0644 /tmp/wan-low-lora/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors /ComfyUI/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors && \
    rm -rf /tmp/wan-low-lora
RUN hf download "hf://creatormirai/AssumethePosition@6dc25ae278b05261d7bac5c3b6a87420223db6a9/readyforbj_WAN22_000001250_high_noise.safetensors" --local-dir /tmp/assume-high --force-download && \
    install -m 0644 /tmp/assume-high/readyforbj_WAN22_000001250_high_noise.safetensors /ComfyUI/models/loras/WAN22_assume_the_position_high.safetensors && \
    echo "71c7dc04d49dbcf69da97ece2fe682fa9cfef24818b8fbd7c31d3825cab1543f  /ComfyUI/models/loras/WAN22_assume_the_position_high.safetensors" | sha256sum -c - && \
    rm -rf /tmp/assume-high
RUN hf download "hf://creatormirai/AssumethePosition@6dc25ae278b05261d7bac5c3b6a87420223db6a9/readyforbj_WAN22_000001250_low_noise.safetensors" --local-dir /tmp/assume-low --force-download && \
    install -m 0644 /tmp/assume-low/readyforbj_WAN22_000001250_low_noise.safetensors /ComfyUI/models/loras/WAN22_assume_the_position_low.safetensors && \
    echo "7ddba644de1d6822ca7f83d69adce8862218e3841ee69fcc9227ecdbd8161a20  /ComfyUI/models/loras/WAN22_assume_the_position_low.safetensors" | sha256sum -c - && \
    rm -rf /tmp/assume-low
RUN hf download "hf://helpfff/airblow@73876392857cd0c3d397ec0656de7e79d2dbd213/Airb-high-80.safetensors" --local-dir /tmp/airblow-high --force-download && \
    install -m 0644 /tmp/airblow-high/Airb-high-80.safetensors /ComfyUI/models/loras/Airb-high-80.safetensors && \
    echo "38a40b1f87f2ebe07e85ad9228438eca177a49c5f53e6a8e05c8a88833108b84  /ComfyUI/models/loras/Airb-high-80.safetensors" | sha256sum -c - && \
    rm -rf /tmp/airblow-high
RUN hf download "hf://helpfff/airblow@73876392857cd0c3d397ec0656de7e79d2dbd213/Airb-low-70.safetensors" --local-dir /tmp/airblow-low --force-download && \
    install -m 0644 /tmp/airblow-low/Airb-low-70.safetensors /ComfyUI/models/loras/Airb-low-70.safetensors && \
    echo "6077e20aa161c9a8619a9aadbf63b5e7d4a737c8683048d7f6653c35a71c0c0e  /ComfyUI/models/loras/Airb-low-70.safetensors" | sha256sum -c - && \
    rm -rf /tmp/airblow-low
RUN hf download "hf://dnad244/wan_random_loras@dcc7b8bdb6668741ec4184884a33fac73710d498/Wan_ClothesOnOff_Trend.safetensors" --local-dir /tmp/clothes-on-off --force-download && \
    install -m 0644 /tmp/clothes-on-off/Wan_ClothesOnOff_Trend.safetensors /ComfyUI/models/loras/Wan_ClothesOnOff_Trend.safetensors && \
    echo "a7c10d427736ef18ab414778b54782c62b37bbba17e837da0edcc13c625448c1  /ComfyUI/models/loras/Wan_ClothesOnOff_Trend.safetensors" | sha256sum -c - && \
    rm -rf /tmp/clothes-on-off
RUN hf download "hf://dnad244/wan_random_loras@dcc7b8bdb6668741ec4184884a33fac73710d498/SuddenOutfitChange_V03.safetensors" --local-dir /tmp/sudden-outfit --force-download && \
    install -m 0644 /tmp/sudden-outfit/SuddenOutfitChange_V03.safetensors /ComfyUI/models/loras/SuddenOutfitChange_V03.safetensors && \
    echo "50dac77073e92c13ccbdc5e27687df25596b4607d31da72e56a5c343f10f1450  /ComfyUI/models/loras/SuddenOutfitChange_V03.safetensors" | sha256sum -c - && \
    rm -rf /tmp/sudden-outfit
RUN hf download "hf://billybuckets/tittdrppp@3d4e10f281c7d0b0a3abeb7b2da3d3615856701b/wan 2.2 I2V t1ttydr0p_high_noise.safetensors" --local-dir /tmp/tittdrop-high --force-download && \
    install -m 0644 "/tmp/tittdrop-high/wan 2.2 I2V t1ttydr0p_high_noise.safetensors" /ComfyUI/models/loras/t1ttydr0p_high_noise.safetensors && \
    echo "3121f7f70eefb96261d44d2a10daec14f547dbeb70921cb9a8473ce1da4fbb06  /ComfyUI/models/loras/t1ttydr0p_high_noise.safetensors" | sha256sum -c - && \
    rm -rf /tmp/tittdrop-high
RUN hf download "hf://billybuckets/tittdrppp@3d4e10f281c7d0b0a3abeb7b2da3d3615856701b/wan 2.2 I2V t1ttydr0p_low_noise.safetensors" --local-dir /tmp/tittdrop-low --force-download && \
    install -m 0644 "/tmp/tittdrop-low/wan 2.2 I2V t1ttydr0p_low_noise.safetensors" /ComfyUI/models/loras/t1ttydr0p_low_noise.safetensors && \
    echo "0888e3c1db37d9659e44228e2bed8d7f9fdd6c826d19c566743a74142a1ea11a  /ComfyUI/models/loras/t1ttydr0p_low_noise.safetensors" | sha256sum -c - && \
    rm -rf /tmp/tittdrop-low
RUN hf download "hf://jacobtaylor00124/runup@7e52821eaab551b7e225d1f0dc8869e8b33350c8/IntimateContact_HIGH.safetensors" --local-dir /tmp/intimate-contact-high --force-download && \
    install -m 0644 /tmp/intimate-contact-high/IntimateContact_HIGH.safetensors /ComfyUI/models/loras/IntimateContact_HIGH.safetensors && \
    echo "0707625ccc3830b4f19023961a1eb4f8e3789198a788cb5eac5db7f260697b79  /ComfyUI/models/loras/IntimateContact_HIGH.safetensors" | sha256sum -c - && \
    rm -rf /tmp/intimate-contact-high
RUN hf download "hf://jacobtaylor00124/runup@7e52821eaab551b7e225d1f0dc8869e8b33350c8/IntimateContact_LOW.safetensors" --local-dir /tmp/intimate-contact-low --force-download && \
    install -m 0644 /tmp/intimate-contact-low/IntimateContact_LOW.safetensors /ComfyUI/models/loras/IntimateContact_LOW.safetensors && \
    echo "40499c390f5f3e4b46d20072dde72faa8a7219c3939171b3a840164cd83bc5b1  /ComfyUI/models/loras/IntimateContact_LOW.safetensors" | sha256sum -c - && \
    rm -rf /tmp/intimate-contact-low
RUN hf download "hf://fdrtyu/High_Blowbang@1ccd981177d55df374dca0e538e2766e208a0245/bl0wb4ng_v2-HN-000075.safetensors" --local-dir /tmp/blowbang-high --force-download && \
    install -m 0644 /tmp/blowbang-high/bl0wb4ng_v2-HN-000075.safetensors /ComfyUI/models/loras/bl0wb4ng_v2-HN-000075.safetensors && \
    echo "6bc525c39b7c9576295c0a768f6f38c3ac2475cdd65096649f01ad625548e17b  /ComfyUI/models/loras/bl0wb4ng_v2-HN-000075.safetensors" | sha256sum -c - && \
    rm -rf /tmp/blowbang-high
RUN hf download "hf://fdrtyu/Low_Blowbang@1d8142cbdf40e781f799a169bd023f547d5eb9dc/bl0wb4ng_v2-LN-000075.safetensors" --local-dir /tmp/blowbang-low --force-download && \
    install -m 0644 /tmp/blowbang-low/bl0wb4ng_v2-LN-000075.safetensors /ComfyUI/models/loras/bl0wb4ng_v2-LN-000075.safetensors && \
    echo "a307045cf81c2aa4227aec087b469d9e35a0b668e5f7cd90bc77a0be44b2a464  /ComfyUI/models/loras/bl0wb4ng_v2-LN-000075.safetensors" | sha256sum -c - && \
    rm -rf /tmp/blowbang-low
RUN hf download "hf://TechScribe42/wan22-pub-lora@3adb9ce114f06587eb5c488618e7d49a7acd9a39/I2V_armsqueezeboobs_high2.safetensors" --local-dir /tmp/arm-squeeze-high --force-download && \
    install -m 0644 /tmp/arm-squeeze-high/I2V_armsqueezeboobs_high2.safetensors /ComfyUI/models/loras/I2V_armsqueezeboobs_high2.safetensors && \
    echo "737e4fef41f2de273863720261cafe6c39571cc77c86ba513fe6032573a3ee55  /ComfyUI/models/loras/I2V_armsqueezeboobs_high2.safetensors" | sha256sum -c - && \
    rm -rf /tmp/arm-squeeze-high
RUN hf download "hf://TechScribe42/wan22-pub-lora@3adb9ce114f06587eb5c488618e7d49a7acd9a39/I2V_armsqueezeboobs_low2.safetensors" --local-dir /tmp/arm-squeeze-low --force-download && \
    install -m 0644 /tmp/arm-squeeze-low/I2V_armsqueezeboobs_low2.safetensors /ComfyUI/models/loras/I2V_armsqueezeboobs_low2.safetensors && \
    echo "3d6606dd5e169c961fe73414d2e4140269c2f402be08077c98fd2df962138d21  /ComfyUI/models/loras/I2V_armsqueezeboobs_low2.safetensors" | sha256sum -c - && \
    rm -rf /tmp/arm-squeeze-low
RUN hf download "hf://wxwhj/lora@7dfb4696ffdd9c72a729bf9d9cec424998537eb7/W22_NSFW_Posing_Nude_i2v_HN_v2.safetensors" --local-dir /tmp/posing-nude-high --force-download && \
    install -m 0644 /tmp/posing-nude-high/W22_NSFW_Posing_Nude_i2v_HN_v2.safetensors /ComfyUI/models/loras/W22_NSFW_Posing_Nude_i2v_HN_v2.safetensors && \
    echo "3da32a0d5b2bf68be68406059ae6f9d4542643dc94000f89d9a02a37fb025759  /ComfyUI/models/loras/W22_NSFW_Posing_Nude_i2v_HN_v2.safetensors" | sha256sum -c - && \
    rm -rf /tmp/posing-nude-high
RUN hf download "hf://wxwhj/lora@7dfb4696ffdd9c72a729bf9d9cec424998537eb7/W22_NSFW_Posing_Nude_i2v_LN_v2.safetensors" --local-dir /tmp/posing-nude-low --force-download && \
    install -m 0644 /tmp/posing-nude-low/W22_NSFW_Posing_Nude_i2v_LN_v2.safetensors /ComfyUI/models/loras/W22_NSFW_Posing_Nude_i2v_LN_v2.safetensors && \
    echo "40f0deb6c24ba640a2187749ce5c76d7772a24d755345fb622cf61d061fee70e  /ComfyUI/models/loras/W22_NSFW_Posing_Nude_i2v_LN_v2.safetensors" | sha256sum -c - && \
    rm -rf /tmp/posing-nude-low
RUN hf download "hf://Chitap78/wansf22@1837f61c570ec79960f8996d0ccd46576b1a1523/Cat_Walk_Forward_Wan2.2_I2V_High-A14B_v1.0.safetensors" --local-dir /tmp/catwalk-high --force-download && \
    install -m 0644 /tmp/catwalk-high/Cat_Walk_Forward_Wan2.2_I2V_High-A14B_v1.0.safetensors /ComfyUI/models/loras/Cat_Walk_Forward_Wan2.2_I2V_High-A14B_v1.0.safetensors && \
    echo "4f456c5af5612484ec9adaf13ab4cfbaaaef5f54b6c907cae9284635ad793aeb  /ComfyUI/models/loras/Cat_Walk_Forward_Wan2.2_I2V_High-A14B_v1.0.safetensors" | sha256sum -c - && \
    rm -rf /tmp/catwalk-high
RUN hf download "hf://Chitap78/wansf22@1837f61c570ec79960f8996d0ccd46576b1a1523/Cat_Walk_Forward_Wan2.2_I2V_Low-A14B_v1.0.safetensors" --local-dir /tmp/catwalk-low --force-download && \
    install -m 0644 /tmp/catwalk-low/Cat_Walk_Forward_Wan2.2_I2V_Low-A14B_v1.0.safetensors /ComfyUI/models/loras/Cat_Walk_Forward_Wan2.2_I2V_Low-A14B_v1.0.safetensors && \
    echo "6f2c09c5f5b2295a6230e4c49eacaeef2de61ee8958e41d3a807ccae36f0fa93  /ComfyUI/models/loras/Cat_Walk_Forward_Wan2.2_I2V_Low-A14B_v1.0.safetensors" | sha256sum -c - && \
    rm -rf /tmp/catwalk-low
RUN echo "Wan model refresh: ${MODEL_REFRESH}" && \
    hf download "${WAN_HIGH_NOISE_MODEL_URI}" --local-dir /tmp/wan-high --force-download && \
    install -m 0644 /tmp/wan-high/split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors /ComfyUI/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors && \
    echo "${WAN_HIGH_NOISE_MODEL_SHA256}  /ComfyUI/models/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors" | sha256sum -c - && \
    rm -rf /tmp/wan-high

RUN mkdir -p /ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife && \
    hf download "hf://hfmaster/models-moved@cab6dcee2fbb05e190dbb8f536fbdaa489031a14/rife/rife49.pth" --local-dir /tmp/rife --force-download && \
    install -m 0644 /tmp/rife/rife/rife49.pth /ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife/rife49.pth && \
    rm -rf /tmp/rife


COPY . .
RUN mkdir -p /ComfyUI/input && cp /example_image.png /ComfyUI/input/example_image.png
RUN mkdir -p /ComfyUI/user/default/ComfyUI-Manager
COPY config.ini /ComfyUI/user/default/ComfyUI-Manager/config.ini
COPY extra_model_paths.yaml /ComfyUI/extra_model_paths.yaml
RUN chmod +x /entrypoint.sh

CMD ["/entrypoint.sh"]
