package com.memeai.app;

/**
 * llama.cpp 的 Java 门面：一个实例 = 一份模型 + 上下文 + 对话历史。
 * 所有方法都会阻塞，必须在后台线程调用。
 */
public final class LlamaBridge {

    static {
        System.loadLibrary("memeai");
    }

    private static native long nativeLoad(String path, String sysPrompt, int nCtx, int threads);

    private static native void nativeReset(long h);

    private static native void nativeFree(long h);

    private static native boolean nativeBegin(long h, String user, int maxTokens, float temp, float topP);

    private static native String nativeNext(long h);

    private static native String nativeEnd(long h);

    public interface Callback {
        void onDelta(String piece);
    }

    private long handle;

    public boolean load(String modelPath, String sysPrompt, int nCtx, int threads) {
        handle = nativeLoad(modelPath, sysPrompt, nCtx, threads);
        return handle != 0;
    }

    public boolean isLoaded() {
        return handle != 0;
    }

    public void reset() {
        if (handle != 0) nativeReset(handle);
    }

    public void close() {
        if (handle != 0) {
            nativeFree(handle);
            handle = 0;
        }
    }

    /** 阻塞生成一整段回复；失败返回 null。 */
    public String chat(String user, int maxTokens, float temp, float topP, Callback cb) {
        if (handle == 0) return null;
        if (!nativeBegin(handle, user, maxTokens, temp, topP)) return null;
        StringBuilder sb = new StringBuilder();
        while (true) {
            String d = nativeNext(handle);
            if (d == null) break;
            sb.append(d);
            if (cb != null) cb.onDelta(d);
        }
        String full = nativeEnd(handle);
        return full != null ? full : sb.toString();
    }
}