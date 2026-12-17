package com.memeai.app;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.Dialog;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.GridLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 热梗AI v4.0 —— 纯原生界面（不用 WebView），模型推理照旧走 native（llama.cpp）。
 *
 * 界面全部是代码生成的 Android 原生 View：顶栏 / 消息 ScrollView / 横向建议问题 / 底部输入框 /
 * 「关于」对话框（数据卡片、训练结果、表情包墙）。消息气泡由 TextView + 可选的表情包 ImageView 组成。
 *
 * 模型：复用 filesDir/qwen-meme-v3-q4km.gguf（v2.0 已释放过就直接用），没有则从 GitHub Release 下载一次。
 *
 * 不写 lambda（bootclasspath=android.jar 时 javac 没有 LambdaMetafactory）。
 */
public class MainActivity extends Activity {

    private static final String TAG = "MemeAI";
    private static final int C_BG = Color.parseColor("#0b0c10");
    private static final int C_PANEL = Color.parseColor("#14161d");
    private static final int C_PANEL2 = Color.parseColor("#1a1d27");
    private static final int C_LINE = Color.parseColor("#242836");
    private static final int C_TEXT = Color.parseColor("#ececf1");
    private static final int C_MUTED = Color.parseColor("#98a0b3");
    private static final int C_ACCENT = Color.parseColor("#ff7a45");
    private static final int C_ACCENT2 = Color.parseColor("#ffb347");
    private static final int C_BUBBLE_AI = Color.parseColor("#1b1f2b");
    private static final int C_PILL_BG = Color.parseColor("#2a1a12");
    private static final int C_PILL_TEXT = Color.parseColor("#ffb38f");

    private static final String MODEL_NAME = "qwen-meme-v3-q4km.gguf";
    private static final String MODEL_URL = "https://github.com/frank-bonus18/meme-ai/releases/download/v3.0/qwen-meme-v3-q4km.gguf";
    private static final String SYS_PROMPT_FILE = "system_prompt.txt";
    private static final int N_CTX = 4096;
    private static final int MAX_TOKENS = 120;
    private static final float TEMP = 0.75f;
    private static final float TOP_P = 0.9f;

    private static final Pattern STICKER_RE = Pattern.compile("\\[表情[:：]\\s*([^\\[\\]\\n]{1,6})\\s*\\]");

    private static final String[] STICKER_NAMES = {"笑死", "无语", "摸鱼", "加油", "晚安", "震惊", "委屈", "吃瓜", "点赞", "栓Q", "狗头", "破防"};
    private static final String[] STICKER_IDS = {"xiaosi", "wuyu", "moyu", "jiayou", "wanan", "zhenjing", "weiqu", "chigua", "dianzan", "shuanq", "goutou", "pofang"};
    private static final String[] STICKER_DESCS = {"谢谢，有被笑到", "emmm…无语", "摸鱼儿~", "加油打工人", "晚安睡猫", "张嘴惊讶猫", "含泪橘猫", "吃瓜看热闹", "橘猫点赞", "我真的栓Q", "手动狗头", "破大防了"};
    private static final String[] CHIPS = {"今天加班到十点，人已经麻了", "我又胖了三斤，好难过", "周末不知道干嘛，给点建议", "室友半夜打游戏太吵了", "面试官问我有什么缺点"};
    private static final String GREETING = "在的，随便聊。加班、减肥、周末怎么过、室友太吵……说一句试试？[表情:狗头]";
    private static final String FALLBACK = "好家伙，我这会儿脑子卡壳了，换个说法再试试？[表情:破防]";

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Object genLock = new Object();
    private final Map<String, String> nameToId = new HashMap<String, String>();
    private final Map<String, Bitmap> stickerCache = new HashMap<String, Bitmap>();

    private LlamaBridge bridge;
    private volatile boolean modelReady = false;
    private volatile boolean busy = false;
    private SharedPreferences prefs;
    private File wwwDir;

    // 视图
    private FrameLayout root;
    private ScrollView msgScroll;
    private LinearLayout msgBox;
    private LinearLayout chipsRow;
    private EditText input;
    private TextView sendBtn;
    private LinearLayout loadingView;
    private TextView loadingText;
    private ProgressBar progressBar;
    private TextView modeDesc;

    private final class Bubble {
        LinearLayout col;
        TextView text;
        ImageView img;
        TextView cap;
        String stickerName = null;
        String raw = "";
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("memeai", MODE_PRIVATE);
        wwwDir = new File(getFilesDir(), "www");
        for (int i = 0; i < STICKER_NAMES.length; i++) nameToId.put(STICKER_NAMES[i], STICKER_IDS[i]);

        int bg = C_BG;
        getWindow().setStatusBarColor(bg);
        getWindow().setNavigationBarColor(bg);

        root = new FrameLayout(this);
        root.setBackgroundColor(bg);

        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setBackgroundColor(bg);
        root.addView(page, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        page.addView(buildTopBar(), new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(56)));
        page.addView(divider(), new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // 消息区（占满剩余高度）
        msgScroll = new ScrollView(this);
        msgScroll.setFillViewport(true);
        msgScroll.setVerticalScrollBarEnabled(false);
        msgScroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        msgBox = new LinearLayout(this);
        msgBox.setOrientation(LinearLayout.VERTICAL);
        msgBox.setPadding(dp(10), dp(10), dp(10), dp(10));
        msgScroll.addView(msgBox, new ScrollView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        page.addView(msgScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // 建议问题：一条横向滚动
        HorizontalScrollView hsv = new HorizontalScrollView(this);
        hsv.setHorizontalScrollBarEnabled(false);
        hsv.setOverScrollMode(View.OVER_SCROLL_NEVER);
        chipsRow = new LinearLayout(this);
        chipsRow.setOrientation(LinearLayout.HORIZONTAL);
        chipsRow.setPadding(dp(10), dp(4), dp(10), dp(4));
        hsv.addView(chipsRow, new HorizontalScrollView.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        page.addView(hsv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        buildChips();

        // 输入框 + 发送
        page.addView(buildComposer(), new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // 加载页盖在上面
        buildLoadingView();
        root.addView(loadingView, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        setContentView(root);

        // 表情包 / system prompt 要在第一条欢迎语渲染前就位，这里同步解一下（只有 ~4MB，很快）
        try {
            ensureWww();
        } catch (Throwable t) {
            Log.e(TAG, "ensureWww(early) error", t);
        }

        addAssistantMessage(GREETING, false);

        worker.execute(new Runnable() {
            @Override
            public void run() {
                bootstrap();
            }
        });
    }

    // ======================= 界面搭建 =======================

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private View divider() {
        View v = new View(this);
        v.setBackgroundColor(C_LINE);
        return v;
    }

    private GradientDrawable round(int fill, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fill);
        g.setCornerRadius(dp(Math.round(radiusDp)));
        return g;
    }

    private GradientDrawable roundStroke(int fill, int stroke, float radiusDp) {
        GradientDrawable g = round(fill, radiusDp);
        g.setStroke(dp(1), stroke);
        return g;
    }

    private View buildTopBar() {
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(14), 0, dp(14), 0);
        bar.setBackgroundColor(C_BG);

        TextView logo = new TextView(this);
        logo.setText("梗");
        logo.setTextColor(Color.parseColor("#1a0d05"));
        logo.setTextSize(18);
        logo.setTypeface(Typeface.DEFAULT_BOLD);
        logo.setGravity(Gravity.CENTER);
        GradientDrawable lg = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{C_ACCENT, C_ACCENT2});
        lg.setCornerRadius(dp(10));
        logo.setBackground(lg);
        bar.addView(logo, new LinearLayout.LayoutParams(dp(34), dp(34)));

        LinearLayout txt = new LinearLayout(this);
        txt.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams txtLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        txtLp.leftMargin = dp(10);
        TextView t1 = new TextView(this);
        t1.setText("热梗 AI");
        t1.setTextColor(C_TEXT);
        t1.setTextSize(16);
        t1.setTypeface(Typeface.DEFAULT_BOLD);
        txt.addView(t1);
        TextView t2 = new TextView(this);
        t2.setText("会正常说话，也会发狗头");
        t2.setTextColor(C_MUTED);
        t2.setTextSize(11);
        txt.addView(t2);
        bar.addView(txt, txtLp);

        TextView info = new TextView(this);
        info.setText("关于");
        info.setTextColor(C_MUTED);
        info.setTextSize(13);
        info.setPadding(dp(12), dp(5), dp(12), dp(5));
        info.setBackground(roundStroke(Color.TRANSPARENT, C_LINE, 999));
        info.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showAbout();
            }
        });
        bar.addView(info);
        return bar;
    }

    private View buildComposer() {
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(Color.parseColor("#101219"));
        bar.setPadding(dp(10), dp(8), dp(10), dp(10));

        input = new EditText(this);
        input.setHint("说点什么…比如：今天加班好累");
        input.setHintTextColor(Color.parseColor("#6f7789"));
        input.setTextColor(C_TEXT);
        input.setTextSize(15);
        input.setSingleLine(true);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setBackground(roundStroke(C_PANEL2, C_LINE, 13));
        input.setPadding(dp(13), dp(10), dp(13), dp(10));
        input.setOnEditorActionListener(new TextView.OnEditorActionListener() {
            @Override
            public boolean onEditorAction(TextView v, int actionId, android.view.KeyEvent event) {
                ask(input.getText().toString());
                return true;
            }
        });
        LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        ilp.rightMargin = dp(8);
        bar.addView(input, ilp);

        sendBtn = new TextView(this);
        sendBtn.setText("发送");
        sendBtn.setTextColor(Color.parseColor("#1a0d05"));
        sendBtn.setTextSize(15);
        sendBtn.setTypeface(Typeface.DEFAULT_BOLD);
        sendBtn.setGravity(Gravity.CENTER);
        sendBtn.setPadding(dp(20), dp(11), dp(20), dp(11));
        GradientDrawable sg = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{C_ACCENT, C_ACCENT2});
        sg.setCornerRadius(dp(13));
        sendBtn.setBackground(sg);
        sendBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ask(input.getText().toString());
            }
        });
        bar.addView(sendBtn);
        return bar;
    }

    private void buildChips() {
        for (int i = 0; i < CHIPS.length; i++) {
            final String c = CHIPS[i];
            TextView chip = new TextView(this);
            chip.setText(c);
            chip.setTextColor(C_TEXT);
            chip.setTextSize(13);
            chip.setSingleLine(true);
            chip.setPadding(dp(12), dp(6), dp(12), dp(6));
            chip.setBackground(roundStroke(C_PANEL2, C_LINE, 999));
            chip.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    ask(c);
                }
            });
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            lp.rightMargin = dp(8);
            chipsRow.addView(chip, lp);
        }
    }

    private void buildLoadingView() {
        loadingView = new LinearLayout(this);
        loadingView.setOrientation(LinearLayout.VERTICAL);
        loadingView.setGravity(Gravity.CENTER);
        loadingView.setBackgroundColor(C_BG);
        loadingView.setPadding(dp(32), dp(32), dp(32), dp(32));

        TextView title = new TextView(this);
        title.setText("热梗AI");
        title.setTextColor(Color.WHITE);
        title.setTextSize(30);
        title.setGravity(Gravity.CENTER);
        loadingView.addView(title);

        TextView sub = new TextView(this);
        sub.setText("本地模型 · Qwen2.5-0.5B + 热梗 LoRA · 离线运行");
        sub.setTextColor(C_MUTED);
        sub.setTextSize(13);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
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
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.topMargin = dp(14);
        loadingView.addView(loadingText, tlp);
    }

    // ======================= 消息气泡 =======================

    private Bubble newBubble(boolean user) {
        Bubble b = new Bubble();
        b.col = new LinearLayout(this);
        b.col.setOrientation(LinearLayout.VERTICAL);
        int fill = user ? 0 : C_BUBBLE_AI;
        GradientDrawable g;
        if (user) {
            g = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{C_ACCENT, C_ACCENT2});
            g.setCornerRadii(new float[]{dp(16), dp(16), dp(16), dp(16), dp(16), dp(16), dp(5), dp(5)});
        } else {
            g = roundStroke(fill, C_LINE, 16);
            g.setCornerRadii(new float[]{dp(16), dp(16), dp(16), dp(16), dp(5), dp(5), dp(16), dp(16)});
        }
        b.col.setBackground(g);
        b.col.setPadding(dp(13), dp(9), dp(13), dp(9));

        b.text = new TextView(this);
        b.text.setTextSize(15);
        b.text.setLineSpacing(0, 1.25f);
        b.col.addView(b.text);
        return b;
    }

    private void appendToRow(LinearLayout row, Bubble b) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(6);
        lp.bottomMargin = dp(6);
        row.addView(b.col, lp);
    }

    /** 添加一条消息（role: true=用户，false=助手）。返回行容器。 */
    private View addMessage(boolean user, String text) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        // 限制气泡最大宽度：用户消息左边留白，助手消息右边留白
        int pad = (int) (getResources().getDisplayMetrics().widthPixels * 0.14);
        if (user) {
            row.setGravity(Gravity.END);
            row.setPadding(pad, 0, 0, 0);
        } else {
            row.setGravity(Gravity.START);
            row.setPadding(0, 0, pad, 0);
        }
        Bubble b = newBubble(user);
        if (user) {
            b.text.setTextColor(Color.parseColor("#1b0d05"));
            b.text.setTypeface(Typeface.DEFAULT_BOLD);
            b.text.setText(text);
        } else {
            b.text.setTextColor(C_TEXT);
            renderAssistant(b, text);
        }
        appendToRow(row, b);
        msgBox.addView(row, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();
        return row;
    }

    private void addAssistantMessage(String text, boolean typing) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setGravity(Gravity.START);
        row.setPadding(0, 0, (int) (getResources().getDisplayMetrics().widthPixels * 0.14), 0);
        Bubble b = newBubble(false);
        b.text.setTextColor(C_TEXT);
        if (typing) {
            b.text.setText("对方正在输入…");
            b.text.setTextColor(C_MUTED);
            b.text.setTypeface(Typeface.DEFAULT, Typeface.ITALIC);
        } else {
            renderAssistant(b, text);
        }
        appendToRow(row, b);
        row.setTag(b);
        msgBox.addView(row, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();
    }

    /** 把原始文本里的 [表情:名称] 拆出来：文字写进 TextView，表情包画成 ImageView 放在下面。 */
    private void renderAssistant(Bubble b, String raw) {
        String name = null;
        String cleaned = raw;
        Matcher m = STICKER_RE.matcher(raw);
        while (m.find()) {
            String n = m.group(1).trim();
            if (nameToId.containsKey(n)) name = n;
        }
        if (name != null) {
            cleaned = STICKER_RE.matcher(raw).replaceAll("");
        }
        cleaned = cleaned.trim();

        // 先尝试把表情包放上去
        if (name != null && b.stickerName == null) {
            String id = nameToId.get(name);
            Bitmap bm = loadSticker(id);
            if (bm != null) {
                b.stickerName = name;
                b.img = new ImageView(MainActivity.this);
                b.img.setImageBitmap(bm);
                b.img.setScaleType(ImageView.ScaleType.FIT_CENTER);
                b.img.setBackgroundColor(Color.parseColor("#0f1117"));
                LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(124), dp(124));
                ilp.topMargin = dp(8);
                b.col.addView(b.img, ilp);

                b.cap = new TextView(MainActivity.this);
                b.cap.setText("表情包 · " + name);
                b.cap.setTextColor(C_MUTED);
                b.cap.setTextSize(11);
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                clp.topMargin = dp(2);
                b.col.addView(b.cap, clp);
            }
        }

        boolean hasSticker = b.stickerName != null;
        if (!TextUtils.isEmpty(cleaned)) {
            b.text.setVisibility(View.VISIBLE);
            b.text.setText(cleaned);
        } else if (hasSticker) {
            b.text.setVisibility(View.GONE);   // 整条只剩表情包
        } else {
            b.text.setVisibility(View.VISIBLE);
            b.text.setText("…");
        }
    }

    private Bitmap loadSticker(String id) {
        if (stickerCache.containsKey(id)) return stickerCache.get(id);
        File f = new File(wwwDir, "stickers/" + id + ".jpg");
        Bitmap bm = BitmapFactory.decodeFile(f.getAbsolutePath());
        if (bm != null) stickerCache.put(id, bm);
        return bm;
    }

    private void scrollToBottom() {
        msgScroll.post(new Runnable() {
            @Override
            public void run() {
                msgScroll.fullScroll(View.FOCUS_DOWN);
            }
        });
    }

    // ======================= 发送 / 生成 =======================

    private void ask(final String q0) {
        final String q = q0 == null ? "" : q0.trim();
        if (q.length() == 0 || busy) return;
        busy = true;
        sendBtn.setEnabled(false);
        sendBtn.setAlpha(0.5f);
        input.setText("");
        addMessage(true, q);

        final LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        row.setGravity(Gravity.START);
        row.setPadding(0, 0, (int) (getResources().getDisplayMetrics().widthPixels * 0.14), 0);
        final Bubble b = newBubble(false);
        b.text.setTextColor(C_MUTED);
        b.text.setTypeface(Typeface.DEFAULT, Typeface.ITALIC);
        b.text.setText("对方正在输入…");
        appendToRow(row, b);
        msgBox.addView(row, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();

        worker.execute(new Runnable() {
            @Override
            public void run() {
                synchronized (genLock) {
                    String full = null;
                    try {
                        if (bridge != null && bridge.isLoaded()) {
                            full = bridge.chat(q, MAX_TOKENS, TEMP, TOP_P, new LlamaBridge.Callback() {
                                @Override
                                public void onDelta(final String piece) {
                                    ui.post(new Runnable() {
                                        @Override
                                        public void run() {
                                            if (b.raw.length() == 0) {
                                                b.text.setTypeface(Typeface.DEFAULT);
                                                b.text.setTextColor(C_TEXT);
                                            }
                                            b.raw = b.raw + piece;
                                            renderAssistant(b, b.raw);
                                            scrollToBottom();
                                        }
                                    });
                                }
                            });
                        }
                    } catch (Throwable t) {
                        Log.e(TAG, "chat error", t);
                    }
                    final String result = full;
                    ui.post(new Runnable() {
                        @Override
                        public void run() {
                            b.text.setTypeface(Typeface.DEFAULT);
                            b.text.setTextColor(C_TEXT);
                            if (result == null || result.length() == 0) {
                                b.raw = FALLBACK;
                                b.text.setText(FALLBACK);
                                renderAssistant(b, FALLBACK);
                            } else {
                                b.raw = result;
                                renderAssistant(b, result);
                            }
                            scrollToBottom();
                            busy = false;
                            sendBtn.setEnabled(true);
                            sendBtn.setAlpha(1f);
                        }
                    });
                }
            }
        });
    }

    // ======================= 启动：界面资源 + 模型 =======================

    private void bootstrap() {
        try {
            ensureWww();
        } catch (Throwable t) {
            Log.e(TAG, "ensureWww error", t);
        }
        prepareModel();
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

    private void ensureWww() throws IOException {
        File index = new File(wwwDir, "index.html");
        File stickers = new File(wwwDir, "stickers");
        if (!index.exists() || !stickers.exists()) {
            copyAssetDir("www", wwwDir);
            Log.i(TAG, "www assets extracted to " + wwwDir);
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

    private void prepareModel() {
        try {
            long t0 = System.currentTimeMillis();
            File modelFile = new File(getFilesDir(), MODEL_NAME);
            ensureModel(modelFile);
            showLoading("正在加载本地模型…", 100);

            String sysPrompt = readFileText(new File(wwwDir, SYS_PROMPT_FILE));
            int threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));
            bridge = new LlamaBridge();
            boolean ok = bridge.load(modelFile.getAbsolutePath(), sysPrompt, N_CTX, threads);
            if (!ok) {
                Log.e(TAG, "native load failed");
                showLoading("模型加载失败，先退回兜底回复模式", -1);
                sleepQuiet(1800);
                return;
            }
            modelReady = true;
            Log.i(TAG, "model ready in " + (System.currentTimeMillis() - t0) + "ms");
        } catch (Throwable t) {
            Log.e(TAG, "prepareModel error: " + t);
            showLoading("模型不可用：" + t.getMessage(), -1);
            sleepQuiet(2200);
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
        try {
            InputStream in = getAssets().open(asset);
            in.close();
            hasAsset = true;
        } catch (Exception ignored) { }
        if (hasAsset) {
            showLoading("首次启动：正在释放模型文件…", 0);
            copyAssetWithProgress(asset, dst);
            stamp.createNewFile();
            return;
        }
        downloadModel(dst);
        stamp.createNewFile();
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
        c.setRequestProperty("User-Agent", "MemeAI-Android/4.0");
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
                if (pct != lastPct) {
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

    private void showLoading(final String msg, final int progress) {
        ui.post(new Runnable() {
            @Override
            public void run() {
                if (loadingText != null && msg != null) loadingText.setText(msg);
                if (progressBar != null && progress >= 0) progressBar.setProgress(progress);
            }
        });
    }

    // ======================= “关于”对话框 =======================

    private TextView tv(String s, int color, float sp) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextColor(color);
        t.setTextSize(sp);
        return t;
    }

    private TextView sectionTitle(String s) {
        TextView t = tv(s, C_TEXT, 15);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(16);
        lp.bottomMargin = dp(8);
        t.setLayoutParams(lp);
        return t;
    }

    private void showAbout() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(18), dp(10), dp(18), dp(18));

        // 数据卡片 2x2
        box.addView(sectionTitle("语料里有什么（build_corpus.py 统计）"));
        String[][] stats = {{"2,290", "段对话"}, {"2.04", "热梗 / 100 字"}, {"92.1%", "对话含梗"}, {"12", "表情包 · 35.1% 回答会发"}};
        for (int r = 0; r < 2; r++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            for (int c = 0; c < 2; c++) {
                int idx = r * 2 + c;
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setGravity(Gravity.CENTER);
                card.setBackground(roundStroke(C_PANEL2, C_LINE, 13));
                card.setPadding(dp(8), dp(10), dp(8), dp(8));
                TextView num = tv(stats[idx][0], C_ACCENT2, 19);
                num.setTypeface(Typeface.DEFAULT_BOLD);
                num.setGravity(Gravity.CENTER);
                TextView lab = tv(stats[idx][1], C_MUTED, 11);
                lab.setGravity(Gravity.CENTER);
                card.addView(num);
                card.addView(lab);
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                clp.leftMargin = dp(4); clp.rightMargin = dp(4); clp.topMargin = dp(6);
                row.addView(card, clp);
            }
            box.addView(row);
        }

        // 训练结果
        box.addView(sectionTitle("训练结果（同一批 6 个问题，同一 system prompt）"));
        String[][] table = {
                {"Qwen2.5-0.5B 原版", "0.0", "0%", "通顺，但不带梗"},
                {"LoRA v2 · 轻量版", "0.80", "33%", "正常说话，偶尔带语气"},
                {"LoRA · 重梗版 350 步", "2.46", "83%", "句句带梗，开始跑题"},
                {"LoRA v3 · 带表情包", "2.76", "100%", "6 条里 2 条主动发了表情包"},
        };
        LinearLayout tbox = new LinearLayout(this);
        tbox.setOrientation(LinearLayout.VERTICAL);
        tbox.setBackground(roundStroke(C_PANEL2, C_LINE, 13));
        tbox.setPadding(dp(10), dp(6), dp(10), dp(8));
        String[] head = {"模型", "密度", "含梗", "观感"};
        tbox.addView(tableRow(head, C_MUTED, false));
        for (String[] r : table) tbox.addView(tableRow(r, C_TEXT, true));
        TextView note = tv("密度单位：次 / 100 字。语料端基准 2.04。0.5B 底座小，带梗和答得准常常顾此失彼；完整对比见仓库 README。", C_MUTED, 11.5f);
        note.setPadding(0, dp(6), 0, 0);
        tbox.addView(note);
        box.addView(tbox);

        // 怎么做的
        box.addView(sectionTitle("怎么做的（三步）"));
        TextView how = tv("· 语料：55 条热梗词典 + 100 段手工对话，扩写成 2290 段、23.4 万字。\n"
                + "· 表情包：模型只输出 [表情:笑死] 这样的短占位符，由代码换成真实图片，不让模型生成图。\n"
                + "· 训练：① 1.46M 字符级小 GPT 从零训（验证链路）；② Qwen2.5-0.5B-Instruct 做 LoRA（真正能说话）。", C_TEXT, 13);
        how.setLineSpacing(0, 1.35f);
        box.addView(how);

        // 表情包墙：3 列
        box.addView(sectionTitle("表情包墙（模型能发的 12 个）"));
        GridLayout grid = new GridLayout(this);
        grid.setColumnCount(3);
        for (int i = 0; i < STICKER_NAMES.length; i++) {
            LinearLayout cell = new LinearLayout(this);
            cell.setOrientation(LinearLayout.VERTICAL);
            cell.setGravity(Gravity.CENTER_HORIZONTAL);
            cell.setBackground(roundStroke(C_PANEL2, C_LINE, 12));
            cell.setPadding(dp(6), dp(6), dp(6), dp(6));
            ImageView iv = new ImageView(this);
            Bitmap bm = loadSticker(STICKER_IDS[i]);
            if (bm != null) iv.setImageBitmap(bm);
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            iv.setBackgroundColor(Color.parseColor("#0f1117"));
            cell.addView(iv, new LinearLayout.LayoutParams(dp(74), dp(74)));
            TextView n = tv(STICKER_NAMES[i], C_PILL_TEXT, 11.5f);
            n.setTypeface(Typeface.DEFAULT_BOLD);
            n.setGravity(Gravity.CENTER);
            n.setPadding(0, dp(4), 0, 0);
            cell.addView(n);
            TextView d = tv(STICKER_DESCS[i], C_MUTED, 10);
            d.setGravity(Gravity.CENTER);
            d.setSingleLine(true);
            cell.addView(d);
            GridLayout.LayoutParams glp = new GridLayout.LayoutParams();
            glp.width = 0;
            glp.columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f);
            glp.leftMargin = dp(3); glp.rightMargin = dp(3); glp.topMargin = dp(6);
            grid.addView(cell, glp);
        }
        box.addView(grid);

        TextView foot = tv("热梗 AI · 训练工程 github.com/frank-bonus18/meme-ai\n表情包图片来自网络，仅作演示；正式使用请替换为有授权的素材", C_MUTED, 11.5f);
        foot.setGravity(Gravity.CENTER);
        foot.setPadding(0, dp(14), 0, 0);
        box.addView(foot);

        ScrollView sv = new ScrollView(this);
        sv.setBackgroundColor(C_PANEL);
        sv.addView(box);
        new AlertDialog.Builder(this)
                .setView(sv)
                .setPositiveButton("关闭", null)
                .show();
    }

    private LinearLayout tableRow(String[] cells, int color, boolean bold) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(6), 0, dp(6));
        float[] weights = {1.35f, 0.55f, 0.55f, 1.7f};
        for (int i = 0; i < cells.length; i++) {
            TextView c = tv(cells[i], color, 12);
            if (bold) c.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
            row.addView(c, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, weights[i]));
        }
        return row;
    }

    // ======================= 生命周期 =======================

    @Override
    public void onBackPressed() {
        super.onBackPressed();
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
        super.onDestroy();
    }
}
