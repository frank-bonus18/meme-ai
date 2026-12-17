// 热梗AI 的 JNI 桥：把 llama.cpp 包成几个简单方法给 Java 调。
// 一个 Session 持有一份模型 + 上下文 + 对话历史，由 Java 侧加锁，单线程使用。
#include <jni.h>
#include <android/log.h>
#include <cstring>
#include <ctime>
#include <string>
#include <utility>
#include <vector>
#include "llama.h"

#define TAG "MemeAI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

struct Session {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    llama_sampler *smpl = nullptr;
    std::vector<std::pair<std::string, std::string>> history;  // 不含 system
    std::string sys;
    std::string reply;      // 当前这一轮已生成的字节
    std::string out_bytes;  // 已输出（去掉不完整 UTF-8 尾巴后）的字节
    int n_past = 0;
    int remaining = 0;
    int n_ctx = 2048;
    int n_batch = 512;
    bool in_gen = false;
};

static void free_sampler(Session *s) {
    if (s->smpl) { llama_sampler_free(s->smpl); s->smpl = nullptr; }
}

// 返回 s 中“完整 UTF-8 字符”的长度（去掉结尾不完整的 1~3 个字节）
static size_t complete_utf8_len(const std::string &s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    // 回退最多 3 个字节，找最后一个首字节
    size_t back = 0;
    while (i > 0 && back < 4 && ((unsigned char) s[i - 1] & 0xC0) == 0x80) { i--; back++; }
    if (i == 0) return n;  // 全是续字节，理论上不会发生
    unsigned char lead = (unsigned char) s[i - 1];
    size_t need;
    if (lead < 0x80) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    else return n;
    size_t have = n - (i - 1);
    if (have >= need) return n;
    return i - 1;
}

static std::string build_prompt(Session *s, const std::string &user_text) {
    std::vector<std::pair<std::string, std::string>> msgs;
    msgs.emplace_back("system", s->sys);
    for (auto &h : s->history) msgs.push_back(h);
    msgs.emplace_back("user", user_text);

    const char *tmpl = llama_model_chat_template(s->model, nullptr);
    if (!tmpl) tmpl = "chatml";
    LOGI("chat template = %s", tmpl);

    std::vector<llama_chat_message> cm;
    cm.reserve(msgs.size());
    size_t total_chars = 0;
    for (auto &m : msgs) {
        cm.push_back({m.first.c_str(), m.second.c_str()});
        total_chars += m.first.size() + m.second.size();
    }

    std::vector<char> buf(total_chars * 2 + 256);
    int32_t len = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
    if (len > (int32_t) buf.size()) {
        buf.resize(len + 16);
        len = llama_chat_apply_template(tmpl, cm.data(), cm.size(), true, buf.data(), (int32_t) buf.size());
    }
    if (len < 0) {
        LOGE("chat_apply_template failed, fallback to manual chatml");
        std::string p;
        for (auto &m : msgs) p += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
        p += "<|im_start|>assistant\n";
        return p;
    }
    return std::string(buf.data(), (size_t) len);
}

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_memeai_app_LlamaBridge_nativeLoad(JNIEnv *env, jclass, jstring jpath, jstring jsys, jint n_ctx, jint n_threads) {
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    const char *sys = env->GetStringUTFChars(jsys, nullptr);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // 纯 CPU（手机上没有 CUDA；Vulkan 留待以后）
    llama_model *model = llama_model_load_from_file(path, mp);  // 失败会自动降级 no-mmap
    if (!model) {
        LOGE("failed to load model: %s", path);
        env->ReleaseStringUTFChars(jpath, path);
        env->ReleaseStringUTFChars(jsys, sys);
        return 0;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = 512;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        LOGE("failed to create context");
        llama_model_free(model);
        env->ReleaseStringUTFChars(jpath, path);
        env->ReleaseStringUTFChars(jsys, sys);
        return 0;
    }
    Session *s = new Session();
    s->model = model;
    s->ctx = ctx;
    s->vocab = llama_model_get_vocab(model);
    s->sys = sys;
    s->n_ctx = n_ctx;
    s->n_past = 0;
    LOGI("model loaded: %s, n_ctx=%d, threads=%d, n_vocab=%d", path, n_ctx, n_threads, llama_vocab_n_tokens(s->vocab));
    env->ReleaseStringUTFChars(jpath, path);
    env->ReleaseStringUTFChars(jsys, sys);
    return (jlong) s;
}

JNIEXPORT void JNICALL
Java_com_memeai_app_LlamaBridge_nativeReset(JNIEnv *, jclass, jlong h) {
    Session *s = (Session *) h;
    if (!s) return;
    free_sampler(s);
    s->history.clear();
    s->reply.clear();
    s->out_bytes.clear();
    s->in_gen = false;
    llama_memory_clear(llama_get_memory(s->ctx), true);
    s->n_past = 0;
}

JNIEXPORT void JNICALL
Java_com_memeai_app_LlamaBridge_nativeFree(JNIEnv *, jclass, jlong h) {
    Session *s = (Session *) h;
    if (!s) return;
    free_sampler(s);
    if (s->ctx) llama_free(s->ctx);
    if (s->model) llama_model_free(s->model);
    delete s;
}

JNIEXPORT jboolean JNICALL
Java_com_memeai_app_LlamaBridge_nativeBegin(JNIEnv *env, jclass, jlong h, jstring juser, jint max_tokens, jfloat temp, jfloat top_p) {
    Session *s = (Session *) h;
    if (!s) return JNI_FALSE;
    const char *u = env->GetStringUTFChars(juser, nullptr);
    std::string user_text(u ? u : "");
    env->ReleaseStringUTFChars(juser, u);

    // 上下文预算不够就丢最早的历史（system 永远保留）
    while (!s->history.empty()) {
        std::string p = build_prompt(s, user_text);
        int est = (int) p.size() + 64;   // 1 个汉字≈1 token，字节数>token 数，保守估算
        if (est < s->n_ctx - max_tokens - 32) break;
        s->history.erase(s->history.begin());
        // 历史被裁剪后，KV 里旧的位置也失效了，整段重算
        llama_memory_clear(llama_get_memory(s->ctx), true);
        s->n_past = 0;
    }

    std::string prompt = build_prompt(s, user_text);
    std::vector<llama_token> toks(prompt.size() + 64);
    int n = llama_tokenize(s->vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), false, true);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(s->vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), (int32_t) toks.size(), false, true);
    }
    if (n <= 0) { LOGE("tokenize failed"); return JNI_FALSE; }
    toks.resize(n);
    LOGI("prompt chars=%zu tokens=%d", prompt.size(), n);

    if (n >= (int) s->n_ctx) n = (int) s->n_ctx - 1;  // 极端情况硬截断

    for (int off = 0; off < n; off += s->n_batch) {
        int cnt = n - off < s->n_batch ? n - off : s->n_batch;
        llama_batch batch = llama_batch_get_one(toks.data() + off, cnt);
        int rc = llama_decode(s->ctx, batch);
        if (rc != 0) { LOGE("llama_decode(prompt) rc=%d", rc); return JNI_FALSE; }
    }

    free_sampler(s);
    llama_sampler_chain_params sp = llama_sampler_chain_default_params();
    s->smpl = llama_sampler_chain_init(sp);
    // 轻微重复惩罚，防止 0.5B 复读；温度 / top_p 由调用方给
    llama_sampler_chain_add(s->smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(s->vocab), 64, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(s->smpl, llama_sampler_init_top_k(50));
    llama_sampler_chain_add(s->smpl, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(s->smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(s->smpl, llama_sampler_init_dist((uint32_t) time(nullptr)));

    s->history.emplace_back("user", user_text);
    s->reply.clear();
    s->out_bytes.clear();
    s->remaining = max_tokens;
    s->in_gen = true;
    return JNI_TRUE;
}

// 生成下一个完整片段；返回 null 表示结束（EOS 或达到 max_tokens）
JNIEXPORT jstring JNICALL
Java_com_memeai_app_LlamaBridge_nativeNext(JNIEnv *env, jclass, jlong h) {
    Session *s = (Session *) h;
    if (!s || !s->in_gen || s->remaining <= 0) return nullptr;

    llama_token id = llama_sampler_sample(s->smpl, s->ctx, -1);
    if (llama_vocab_is_eog(s->vocab, id)) {
        s->in_gen = false;
        return nullptr;
    }
    char piece[256];
    int plen = llama_token_to_piece(s->vocab, id, piece, sizeof(piece), 0, false);
    if (plen < 0) {
        std::vector<char> big(-plen + 8);
        plen = llama_token_to_piece(s->vocab, id, big.data(), (int) big.size(), 0, false);
        if (plen > 0) s->reply.append(big.data(), plen);
    } else if (plen > 0) {
        s->reply.append(piece, plen);
    }

    llama_batch batch = llama_batch_get_one(&id, 1);
    int rc = llama_decode(s->ctx, batch);
    if (rc != 0) { LOGE("llama_decode(gen) rc=%d", rc); s->in_gen = false; return nullptr; }
    s->remaining--;

    // 只把完整的 UTF-8 字符吐给 Java（BPE 可能把一个汉字拆成多个 token）
    size_t full = complete_utf8_len(s->reply);
    if (full > s->out_bytes.size()) {
        std::string delta = s->reply.substr(s->out_bytes.size(), full - s->out_bytes.size());
        s->out_bytes = s->reply.substr(0, full);
        return env->NewStringUTF(delta.c_str());
    }
    return nullptr;   // 这一片只是半个字，继续下一个 token
}

// 收尾：把本轮回复写进历史，返回完整回复
JNIEXPORT jstring JNICALL
Java_com_memeai_app_LlamaBridge_nativeEnd(JNIEnv *env, jclass, jlong h) {
    Session *s = (Session *) h;
    if (!s) return env->NewStringUTF("");
    s->in_gen = false;
    free_sampler(s);
    std::string full = s->reply.substr(0, complete_utf8_len(s->reply));
    if (!full.empty()) s->history.emplace_back("assistant", full);
    return env->NewStringUTF(full.c_str());
}

JNIEXPORT jint JNICALL
Java_com_memeai_app_LlamaBridge_nativeHistorySize(JNIEnv *, jclass, jlong h) {
    Session *s = (Session *) h;
    return s ? (jint) s->history.size() : 0;
}

}  // extern "C"