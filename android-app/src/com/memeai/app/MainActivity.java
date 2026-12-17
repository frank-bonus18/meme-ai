package com.memeai.app;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 热梗AI：WebView 负责界面（复用 docs/index.html 的样式和表情包渲染），
 * 真正的模型推理在 native 层（llama.cpp 跑 Q4_K_M 的 Qwen2.5-0.5B + 热梗 LoRA）。
 *
 * 流程：首次启动把 assets/models/*.gguf 复制到 filesDir → nativeLoad 加载模型（几秒）
 *       → 注入 window.AndroidModel → 页面里聊天时流式回调 __memeChunk / __memeDone。
 *
 * 注意：javac 用 android.jar 当 bootclasspath 时没有 LambdaMetafactory，
 *       所以这里全部用匿名内部类，不写 lambda / 方法引用。
 */
public class MainActivity extends Activity {

    private static final String TAG = "MemeAI";
    private static final String BG = "#0b0c10";
    private static final String ASSET_MODEL = "models/qwen-meme-v3-q4km.gguf";
    private static final String SYS_PROMPT_ASSET = "www/system_prompt.txt";
    private static final int N_CTX = 4096;
    private static final int MAX_TOKENS = 120;
    private static final float TEMP = 0.75f;
    private static final float TOP_P = 0.9f;

    private WebView web;
    private FrameLayout root;
    private LinearLayout loadingView;
    private TextView loadingText;
    private ProgressBar progressBar;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Object genLock = new Object();

    private LlamaBridge bridge;
    private volatile boolean modelReady = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        int bg = Color.parseColor(BG);
        getWindow().setStatusBarColor(bg);
        getWindow().setNavigationBarColor(bg);

        root = new FrameLayout(this);
        root.setBackgroundColor(bg);

        web = new WebView(this);
        web.setBackgroundColor(bg);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        s.setBuiltInZoomControls(false);
        s.setSupportZoom(false);
        s.setTextZoom(100);
        web.setOverScrollMode(View.OVER_SCROLL_NEVER);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (uri != null && ("http".equals(uri.getScheme()) || "https".equals(uri.getScheme()))) {
                    try {
                        startActivity(new Intent(Intent.ACTION_VIEW, uri));
                        return true;
                    } catch (Exception ignored) {
                    }
                }
                return false;
            }
        });
        web.addJavascriptInterface(new ModelApi(), "AndroidModel");
        root.addView(web, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        buildLoadingView();
        root.addView(loadingView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        setContentView(root);
        web.loadUrl("file:///android_asset/www/index.html");

        worker.execute(new Runnable() {
            @Override
            public void run() {
                prepareModel();
            }
        });
    }

    private void buildLoadingView() {
        loadingView = new LinearLayout(this);
        loadingView.setOrientation(LinearLayout.VERTICAL);
        loadingView.setGravity(Gravity.CENTER);
        loadingView.setBackgroundColor(Color.parseColor(BG));
        loadingView.setPadding(dp(32), dp(32), dp(32), dp(32));

        TextView title = new TextView(this);
        title.setText("热梗AI");
        title.setTextColor(Color.parseColor("#ffffff"));
        title.setTextSize(30);
        title.setGravity(Gravity.CENTER);
        loadingView.addView(title);

        TextView sub = new TextView(this);
        sub.setText("本地模型 · Qwen2.5-0.5B + 热梗 LoRA · 离线运行");
        sub.setTextColor(Color.parseColor("#9aa0b4"));
        sub.setTextSize(13);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(8);
        loadingView.addView(sub, lp);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(dp(220), dp(8));
        plp.topMargin = dp(28);
        loadingView.addView(progressBar, plp);

        loadingText = new TextView(this);
        loadingText.setText("准备中…");
        loadingText.setTextColor(Color.parseColor("#c8ccd8"));
        loadingText.setTextSize(14);
        loadingText.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.topMargin = dp(14);
        loadingView.addView(loadingText, tlp);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void showLoading(final String msg, final int progress) {
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (loadingText != null) loadingText.setText(msg);
                if (progressBar != null && progress >= 0) progressBar.setProgress(progress);
            }
        });
    }

    private void hideLoading() {
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (loadingView != null) {
                    loadingView.setVisibility(View.GONE);
                    root.removeView(loadingView);
                    loadingView = null;
                    loadingText = null;
                    progressBar = null;
                }
            }
        });
    }

    // ---------- 模型准备 ----------

    private void prepareModel() {
        try {
            long t0 = System.currentTimeMillis();
            File modelFile = new File(getFilesDir(), "qwen-meme-v3-q4km.gguf");
            copyAssetIfNeeded(ASSET_MODEL, modelFile);
            showLoading("正在加载本地模型…", 100);

            String sysPrompt = readAssetText(SYS_PROMPT_ASSET);
            int threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));
            bridge = new LlamaBridge();
            boolean ok = bridge.load(modelFile.getAbsolutePath(), sysPrompt, N_CTX, threads);
            if (!ok) {
                Log.e(TAG, "native load failed");
                showLoading("模型加载失败，已退回本地匹配模式（仍可聊天）", -1);
                ui.postDelayed(new Runnable() {
                    @Override
                    public void run() {
                        hideLoading();
                    }
                }, 2000);
                return;
            }
            modelReady = true;
            Log.i(TAG, "model ready in " + (System.currentTimeMillis() - t0) + "ms");
            hideLoading();
        } catch (Throwable t) {
            Log.e(TAG, "prepareModel error", t);
            showLoading("模型加载失败：" + t.getMessage(), -1);
            ui.postDelayed(new Runnable() {
                @Override
                public void run() {
                    hideLoading();
                }
            }, 2500);
        }
    }

    private void copyAssetIfNeeded(String asset, File dst) throws IOException {
        File stamp = new File(dst.getAbsolutePath() + ".ok");
        if (dst.exists() && stamp.exists() && dst.length() > 0) return;

        long total = -1;
        try { total = getAssets().openFd(asset).getLength(); } catch (Exception ignored) { }
        long copied = 0;
        int lastPct = -1;
        byte[] buf = new byte[1 << 16];
        try (InputStream in = getAssets().open(asset);
             OutputStream out = new FileOutputStream(dst)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                copied += n;
                if (total > 0) {
                    int pct = (int) (copied * 100 / total);
                    if (pct != lastPct && pct % 2 == 0) {
                        lastPct = pct;
                        showLoading("首次启动：正在释放模型文件 " + pct + "%", pct);
                    }
                }
            }
        }
        stamp.createNewFile();
        Log.i(TAG, "copied model asset " + copied + " bytes");
    }

    private String readAssetText(String asset) throws IOException {
        try (InputStream in = getAssets().open(asset)) {
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), "UTF-8");
        }
    }

    // ---------- JS 桥 ----------

    private final class ModelApi {
        @JavascriptInterface
        public boolean ready() {
            return modelReady;
        }

        @JavascriptInterface
        public void start(final String text) {
            if (text == null) return;
            worker.execute(new Runnable() {
                @Override
                public void run() {
                    synchronized (genLock) {
                        String full = null;
                        try {
                            if (bridge == null || !bridge.isLoaded()) {
                                sendJs("window.__memeError && window.__memeError('model not loaded')");
                                return;
                            }
                            full = bridge.chat(text, MAX_TOKENS, TEMP, TOP_P, new LlamaBridge.Callback() {
                                @Override
                                public void onDelta(String piece) {
                                    sendJs("window.__memeChunk && window.__memeChunk(" + JSONObject.quote(piece) + ")");
                                }
                            });
                        } catch (Throwable t) {
                            Log.e(TAG, "chat error", t);
                        }
                        if (full == null) {
                            sendJs("window.__memeError && window.__memeError('generate failed')");
                        } else {
                            sendJs("window.__memeDone && window.__memeDone()");
                        }
                    }
                }
            });
        }

        @JavascriptInterface
        public void reset() {
            worker.execute(new Runnable() {
                @Override
                public void run() {
                    synchronized (genLock) {
                        if (bridge != null) bridge.reset();
                    }
                }
            });
        }
    }

    private void sendJs(final String js) {
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (web != null) web.evaluateJavascript(js, null);
            }
        });
    }

    // ---------- 生命周期 ----------

    @Override
    public void onBackPressed() {
        if (web != null && web.canGoBack()) {
            web.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        modelReady = false;
        worker.execute(new Runnable() {
            @Override
            public void run() {
                if (bridge != null) {
                    bridge.close();
                    bridge = null;
                }
            }
        });
        worker.shutdown();
        if (web != null) {
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
