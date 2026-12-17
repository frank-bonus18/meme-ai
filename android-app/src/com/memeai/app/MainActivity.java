package com.memeai.app;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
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

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 热梗AI v3.0 —— 瘦身壳包 + 界面热更新。
 *
 * 和 v2.0 的区别：
 *   1. APK 里不再打包 398MB 的模型。老用户（装过 v2.0）升级时，模型已经在应用私有目录里，直接复用；
 *      新用户首次启动时从 GitHub Release 下载一次（有进度条，存到 filesDir 的同一个文件名）。
 *   2. 界面从 assets 解到 filesDir/www 加载；启动时 / 点“检查界面更新”时去 GitHub Pages 拉 ui.json，
 *      远端版本号更大就下载 index.html 覆盖后 reload —— 以后改 UI 不用再发安装包。
 *   3. 界面是新的 App 式布局（全屏聊天 + 底部输入框 + “关于”底部面板）。
 *
 * 依旧不写 lambda（bootclasspath=android.jar 时 javac 没有 LambdaMetafactory）。
 */
public class MainActivity extends Activity {

    private static final String TAG = "MemeAI";
    private static final String BG = "#0b0c10";
    private static final String MODEL_NAME = "qwen-meme-v3-q4km.gguf";
    private static final String MODEL_URL = "https://github.com/frank-bonus18/meme-ai/releases/download/v3.0/qwen-meme-v3-q4km.gguf";
    private static final String UI_BASE = "https://frank-bonus18.github.io/meme-ai/";
    private static final String SYS_PROMPT_FILE = "system_prompt.txt";
    private static final int N_CTX = 4096;
    private static final int MAX_TOKENS = 120;
    private static final float TEMP = 0.75f;
    private static final float TOP_P = 0.9f;

    private WebView web;
    private FrameLayout root;
    private LinearLayout loadingView;
    private TextView loadingText;
    private ProgressBar progressBar;
    private SharedPreferences prefs;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Object genLock = new Object();

    private LlamaBridge bridge;
    private volatile boolean modelReady = false;
    private File wwwDir;
    private boolean pageLoaded = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("memeai", MODE_PRIVATE);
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
        wwwDir = new File(getFilesDir(), "www");

        worker.execute(new Runnable() {
            @Override
            public void run() {
                bootstrap();
            }
        });
    }

    private void bootstrap() {
        // 1) 界面文件（assets/www → filesDir/www，之后可以被热更新覆盖）
        try {
            ensureWww();
        } catch (Throwable t) {
            Log.e(TAG, "ensureWww error", t);
        }
        // 2) 先把页面（先显示 bundled 的）挂上去，加载页盖在上面
        final File index = new File(wwwDir, "index.html");
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (web != null) {
                    web.loadUrl("file://" + index.getAbsolutePath());
                    pageLoaded = true;
                }
            }
        });
        // 3) 模型（复用已有的 / 从 asset 拷 / 联网下载一次）
        boolean ok = prepareModel();
        // 4) 关掉加载页
        hideLoading();
        // 5) 后台静默检查界面更新
        checkUiUpdate(false);
    }

    // ---------- 界面文件 ----------

    private int bundledUiVersion() {
        try {
            InputStream in = getAssets().open("www/ui.json");
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[1024];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            in.close();
            JSONObject j = new JSONObject(new String(bos.toByteArray(), "UTF-8"));
            return j.optInt("version", 0);
        } catch (Throwable t) {
            return 0;
        }
    }

    private void ensureWww() throws IOException {
        int bundled = bundledUiVersion();
        int cur = prefs.getInt("ui_version", 0);
        File index = new File(wwwDir, "index.html");
        if (!index.exists() || cur < bundled) {
            copyAssetDir("www", wwwDir);
            prefs.edit().putInt("ui_version", Math.max(cur, bundled)).apply();
            Log.i(TAG, "www extracted, bundled version " + bundled);
        }
    }

    private void copyAssetDir(String assetDir, File dstDir) throws IOException {
        String[] names = getAssets().list(assetDir);
        if (names == null) return;
        if (!dstDir.exists() && !dstDir.mkdirs()) throw new IOException("mkdir failed: " + dstDir);
        for (String name : names) {
            String assetPath = assetDir + "/" + name;
            File dst = new File(dstDir, name);
            String[] sub = getAssets().list(assetPath);
            if (sub != null && sub.length > 0) {
                copyAssetDir(assetPath, dst);
            } else {
                InputStream in = getAssets().open(assetPath);
                OutputStream out = new FileOutputStream(dst);
                byte[] buf = new byte[1 << 16];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                out.close();
                in.close();
            }
        }
    }

    /**
     * 热更新：去 Pages 拉 ui.json，version 比本地大就下载 files 里的文件覆盖 filesDir/www，
     * 然后 reload 页面（如果是手动点的，顺便 toast 结果）。
     */
    private void checkUiUpdate(boolean manual) {
        try {
            int cur = prefs.getInt("ui_version", 0);
            byte[] raw = httpGetBytes(UI_BASE + "ui.json?t=" + System.currentTimeMillis(), 15000);
            JSONObject j = new JSONObject(new String(raw, "UTF-8"));
            int ver = j.optInt("version", 0);
            if (ver <= cur) {
                if (manual) toast("界面已是最新（v" + cur + "）");
                return;
            }
            JSONArray files = j.optJSONArray("files");
            if (files == null || files.length() == 0) {
                if (manual) toast("更新清单为空，跳过");
                return;
            }
            if (manual) toast("发现新界面 v" + ver + "，正在更新…");
            for (int i = 0; i < files.length(); i++) {
                String rel = files.getString(i);
                if (rel.contains("..") || rel.startsWith("/")) continue;   // 只允许相对路径
                byte[] data = httpGetBytes(UI_BASE + rel + "?v=" + ver, 20000);
                File dst = new File(wwwDir, rel);
                File parent = dst.getParentFile();
                if (parent != null && !parent.exists()) parent.mkdirs();
                File tmp = new File(dst.getAbsolutePath() + ".new");
                FileOutputStream fos = new FileOutputStream(tmp);
                fos.write(data);
                fos.close();
                if (dst.exists() && !dst.delete()) throw new IOException("cannot replace " + rel);
                if (!tmp.renameTo(dst)) throw new IOException("rename failed " + rel);
            }
            prefs.edit().putInt("ui_version", ver).apply();
            Log.i(TAG, "ui updated to v" + ver);
            toast("界面已更新到 v" + ver);
            ui.postDelayed(new Runnable() {
                @Override
                public void run() {
                    if (web != null) web.reload();
                }
            }, 900);
        } catch (Throwable t) {
            Log.w(TAG, "checkUiUpdate failed: " + t);
            if (manual) toast("检查更新失败：网络不可用或清单格式不对");
        }
    }

    // ---------- 模型 ----------

    /** @return 模型是否加载成功 */
    private boolean prepareModel() {
        try {
            long t0 = System.currentTimeMillis();
            File modelFile = new File(getFilesDir(), MODEL_NAME);
            ensureModel(modelFile);
            showLoading("正在加载本地模型…", 100);

            File sysFile = new File(wwwDir, SYS_PROMPT_FILE);
            String sysPrompt = readFileText(sysFile);
            int threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));
            bridge = new LlamaBridge();
            boolean ok = bridge.load(modelFile.getAbsolutePath(), sysPrompt, N_CTX, threads);
            if (!ok) {
                Log.e(TAG, "native load failed");
                showLoading("模型加载失败，已退回本地匹配模式（仍可聊天）", -1);
                sleepQuiet(1800);
                return false;
            }
            modelReady = true;
            Log.i(TAG, "model ready in " + (System.currentTimeMillis() - t0) + "ms");
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "prepareModel error: " + t);
            showLoading("模型不可用：" + t.getMessage() + "，先退回本地匹配模式", -1);
            sleepQuiet(2200);
            return false;
        }
    }

    private void ensureModel(File dst) throws IOException {
        File stamp = new File(dst.getAbsolutePath() + ".ok");
        if (dst.exists() && stamp.exists() && dst.length() > 1000000L) {
            Log.i(TAG, "reuse existing model: " + dst.length() + " bytes");
            return;
        }
        String asset = "models/" + MODEL_NAME;
        boolean hasAsset = false;
        try { hasAsset = assetExists(asset); } catch (Exception ignored) { }
        if (hasAsset) {
            showLoading("首次启动：正在释放模型文件…", 0);
            copyAssetWithProgress(asset, dst);
            stamp.createNewFile();
            return;
        }
        downloadModel(dst);
        stamp.createNewFile();
    }

    private boolean assetExists(String path) {
        try {
            InputStream in = getAssets().open(path);
            in.close();
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    private void copyAssetWithProgress(String asset, File dst) throws IOException {
        long total = -1;
        try { total = getAssets().openFd(asset).getLength(); } catch (Exception ignored) { }
        InputStream in = getAssets().open(asset);
        FileOutputStream out = new FileOutputStream(dst);
        byte[] buf = new byte[1 << 16];
        long copied = 0;
        int lastPct = -1, n;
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
        out.close();
        in.close();
    }

    private void downloadModel(File dst) throws IOException {
        showLoading("首次使用：正在下载模型 0%（约 400MB，仅下载一次）", 0);
        File tmp = new File(dst.getAbsolutePath() + ".part");
        HttpURLConnection c = (HttpURLConnection) new URL(MODEL_URL).openConnection();
        c.setConnectTimeout(20000);
        c.setReadTimeout(30000);
        c.setInstanceFollowRedirects(true);
        c.setRequestProperty("User-Agent", "MemeAI-Android/3.0");
        int code = c.getResponseCode();
        if (code != 200) throw new IOException("HTTP " + code);
        long total = c.getContentLengthLong();
        InputStream in = c.getInputStream();
        FileOutputStream out = new FileOutputStream(tmp);
        byte[] buf = new byte[1 << 16];
        long copied = 0;
        int lastPct = -1, n;
        while ((n = in.read(buf)) > 0) {
            out.write(buf, 0, n);
            copied += n;
            if (total > 0) {
                int pct = (int) (copied * 100 / total);
                if (pct != lastPct && pct % 1 == 0) {
                    lastPct = pct;
                    showLoading("首次使用：正在下载模型 " + pct + "%（约 " + (total >> 20) + "MB，仅下载一次）", pct);
                }
            }
        }
        out.close();
        in.close();
        c.disconnect();
        if (total > 0 && copied != total) throw new IOException("download incomplete " + copied + "/" + total);
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) throw new IOException("rename failed");
        Log.i(TAG, "model downloaded " + copied + " bytes");
    }

    private byte[] httpGetBytes(String url, int timeoutMs) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(timeoutMs);
        c.setReadTimeout(timeoutMs);
        c.setInstanceFollowRedirects(true);
        c.setRequestProperty("User-Agent", "MemeAI-Android/3.0");
        c.setRequestProperty("Cache-Control", "no-cache");
        int code = c.getResponseCode();
        if (code != 200) throw new IOException("HTTP " + code + " for " + url);
        InputStream in = c.getInputStream();
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        in.close();
        c.disconnect();
        return bos.toByteArray();
    }

    private String readFileText(File f) throws IOException {
        FileInputStream in = new FileInputStream(f);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[4096];
        int n;
        while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
        in.close();
        return new String(bos.toByteArray(), "UTF-8");
    }

    private static void sleepQuiet(long ms) {
        try { Thread.sleep(ms); } catch (InterruptedException ignored) { }
    }

    // ---------- 加载页 ----------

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
                if (loadingText != null && msg != null) loadingText.setText(msg);
                if (progressBar != null && progress >= 0) progressBar.setProgress(progress);
            }
        });
    }

    private void hideLoading() {
        // 等页面加载完（最多 3 秒）再掀开加载页，避免闪一下空白
        long waited = 0;
        while (!pageLoaded && waited < 3000) {
            sleepQuiet(50);
            waited += 50;
        }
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

    // ---------- JS 桥 ----------

    private void toast(final String msg) {
        sendJs("window.__memeToast && window.__memeToast(" + JSONObject.quote(msg) + ")");
    }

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

        @JavascriptInterface
        public void checkUpdate() {
            worker.execute(new Runnable() {
                @Override
                public void run() {
                    checkUiUpdate(true);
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
