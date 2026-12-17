package com.memeai.app;

import android.app.Activity;
import android.app.Dialog;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.TextUtils;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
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
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 热梗AI v4.1 —— Material 3（Material You 紫）风格，纯原生 View，无 WebView。
 *
 * 配色用 M3 baseline light scheme（primary #6750A4 / surface #FEF7FF / primaryContainer #EADDFF …），
 * 圆角、气泡尾部小角、Filter Chip、Filled Button、FAB 式发送圆钮、28dp 圆角对话框都按 M3 规范来。
 * 推理仍是 llama.cpp（JNI）。
 */
public class MainActivity extends Activity {

    private static final String TAG = "MemeAI";

    // ---- M3 baseline light color scheme (purple) ----
    private static final int C_PRIMARY = Color.parseColor("#6750A4");
    private static final int C_ON_PRIMARY = Color.parseColor("#FFFFFF");
    private static final int C_PRIMARY_CONTAINER = Color.parseColor("#EADDFF");
    private static final int C_ON_PRIMARY_CONTAINER = Color.parseColor("#21005D");
    private static final int C_SECONDARY = Color.parseColor("#625B71");
    private static final int C_SECONDARY_CONTAINER = Color.parseColor("#E8DEF8");
    private static final int C_ON_SECONDARY_CONTAINER = Color.parseColor("#1D192B");
    private static final int C_SURFACE = Color.parseColor("#FEF7FF");
    private static final int C_ON_SURFACE = Color.parseColor("#1D1B20");
    private static final int C_SURFACE_VARIANT = Color.parseColor("#E7E0EC");
    private static final int C_ON_SURFACE_VARIANT = Color.parseColor("#49454F");
    private static final int C_OUTLINE = Color.parseColor("#79747E");
    private static final int C_OUTLINE_VARIANT = Color.parseColor("#CAC4D0");
    private static final int C_SURFACE_LOWEST = Color.parseColor("#FFFFFF");
    private static final int C_SURFACE_LOW = Color.parseColor("#F7F2FA");
    private static final int C_SURFACE_CONTAINER = Color.parseColor("#F3EDF7");
    private static final int C_SURFACE_HIGH = Color.parseColor("#ECE6F0");
    private static final int C_SURFACE_HIGHEST = Color.parseColor("#E6E0E9");
    private static final int C_TERTIARY_CONTAINER = Color.parseColor("#FFD8E4");
    private static final int C_ON_TERTIARY_CONTAINER = Color.parseColor("#31111D");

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

    private FrameLayout root;
    private ScrollView msgScroll;
    private LinearLayout msgBox;
    private LinearLayout chipsRow;
    private EditText input;
    private TextView sendBtn;
    private LinearLayout loadingView;
    private TextView loadingText;
    private ProgressBar progressBar;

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

        getWindow().setStatusBarColor(C_SURFACE);
        getWindow().setNavigationBarColor(C_SURFACE);
        View decor = getWindow().getDecorView();
        int flags = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR;
        if (Build.VERSION.SDK_INT >= 26) flags |= View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR;
        decor.setSystemUiVisibility(flags);

        root = new FrameLayout(this);
        root.setBackgroundColor(C_SURFACE);

        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setBackgroundColor(C_SURFACE);
        root.addView(page, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        page.addView(buildTopBar(), new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(64)));

        // 消息区（占满剩余高度）
        msgScroll = new ScrollView(this);
        msgScroll.setFillViewport(true);
        msgScroll.setVerticalScrollBarEnabled(false);
        msgScroll.setOverScrollMode(View.OVER_SCROLL_NEVER);
        msgBox = new LinearLayout(this);
        msgBox.setOrientation(LinearLayout.VERTICAL);
        msgBox.setPadding(dp(12), dp(8), dp(12), dp(8));
        msgScroll.addView(msgBox, new ScrollView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        page.addView(msgScroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // 建议问题：一条横向滚动（Filter Chip）
        HorizontalScrollView hsv = new HorizontalScrollView(this);
        hsv.setHorizontalScrollBarEnabled(false);
        hsv.setOverScrollMode(View.OVER_SCROLL_NEVER);
        chipsRow = new LinearLayout(this);
        chipsRow.setOrientation(LinearLayout.HORIZONTAL);
        chipsRow.setPadding(dp(12), dp(4), dp(12), dp(6));
        hsv.addView(chipsRow, new HorizontalScrollView.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        page.addView(hsv, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        buildChips();

        // 输入区（M3 search-bar 样式：胶囊输入框 + 圆形发送钮）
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

    // ======================= 工具 =======================

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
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

    /** 四个角分别指定圆角（顺序：左上、右上、右下、左下），单位 dp */
    private GradientDrawable radii(int fill, int tl, int tr, int br, int bl) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fill);
        g.setCornerRadii(new float[]{dp(tl), dp(tl), dp(tr), dp(tr), dp(br), dp(br), dp(bl), dp(bl)});
        return g;
    }

    // ======================= 顶栏（M3 TopAppBar） =======================

    private View buildTopBar() {
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(dp(16), 0, dp(8), 0);
        bar.setBackgroundColor(C_SURFACE);

        TextView logo = new TextView(this);
        logo.setText("梗");
        logo.setTextColor(C_ON_PRIMARY_CONTAINER);
        logo.setTextSize(19);
        logo.setTypeface(Typeface.DEFAULT_BOLD);
        logo.setGravity(Gravity.CENTER);
        logo.setBackground(round(C_PRIMARY_CONTAINER, 12));
        bar.addView(logo, new LinearLayout.LayoutParams(dp(40), dp(40)));

        TextView title = new TextView(this);
        title.setText("热梗 AI");
        title.setTextColor(C_ON_SURFACE);
        title.setTextSize(22);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        tlp.leftMargin = dp(12);
        bar.addView(title, tlp);

        TextView info = new TextView(this);
        info.setText("关于");
        info.setTextColor(C_PRIMARY);
        info.setTextSize(14);
        info.setTypeface(Typeface.DEFAULT_BOLD);
        info.setPadding(dp(14), dp(9), dp(14), dp(9));
        info.setBackground(round(Color.TRANSPARENT, 999));
        info.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                showAbout();
            }
        });
        bar.addView(info);
        return bar;
    }

    // ======================= 输入区 =======================

    private View buildComposer() {
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(C_SURFACE);
        bar.setPadding(dp(12), dp(4), dp(12), dp(12));

        input = new EditText(this);
        input.setHint("说点什么…比如：今天加班好累");
        input.setHintTextColor(C_ON_SURFACE_VARIANT);
        input.setTextColor(C_ON_SURFACE);
        input.setTextSize(15);
        input.setSingleLine(true);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND);
        input.setBackground(round(C_SURFACE_HIGH, 28));
        input.setPadding(dp(18), dp(12), dp(18), dp(12));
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

        // M3 Filled Button（圆形，主色），用 ↑ 当发送图标
        sendBtn = new TextView(this);
        sendBtn.setText("↑");
        sendBtn.setTextColor(C_ON_PRIMARY);
        sendBtn.setTextSize(22);
        sendBtn.setTypeface(Typeface.DEFAULT_BOLD);
        sendBtn.setGravity(Gravity.CENTER);
        sendBtn.setBackground(round(C_PRIMARY, 999));
        sendBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ask(input.getText().toString());
            }
        });
        bar.addView(sendBtn, new LinearLayout.LayoutParams(dp(48), dp(48)));
        return bar;
    }

    private void buildChips() {
        for (int i = 0; i < CHIPS.length; i++) {
            final String c = CHIPS[i];
            TextView chip = new TextView(this);
            chip.setText(c);
            chip.setTextColor(C_ON_SURFACE_VARIANT);
            chip.setTextSize(14);
            chip.setSingleLine(true);
            chip.setGravity(Gravity.CENTER_VERTICAL);
            chip.setPadding(dp(14), dp(7), dp(14), dp(7));
            chip.setBackground(roundStroke(C_SURFACE_LOW, C_OUTLINE_VARIANT, 8));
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

    // ======================= 加载页 =======================

    private void buildLoadingView() {
        loadingView = new LinearLayout(this);
        loadingView.setOrientation(LinearLayout.VERTICAL);
        loadingView.setGravity(Gravity.CENTER);
        loadingView.setBackgroundColor(C_SURFACE);
        loadingView.setPadding(dp(32), dp(32), dp(32), dp(32));

        TextView logo = new TextView(this);
        logo.setText("梗");
        logo.setTextColor(C_ON_PRIMARY_CONTAINER);
        logo.setTextSize(34);
        logo.setTypeface(Typeface.DEFAULT_BOLD);
        logo.setGravity(Gravity.CENTER);
        logo.setBackground(round(C_PRIMARY_CONTAINER, 22));
        loadingView.addView(logo, new LinearLayout.LayoutParams(dp(80), dp(80)));

        TextView title = new TextView(this);
        title.setText("热梗AI");
        title.setTextColor(C_ON_SURFACE);
        title.setTextSize(28);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(18);
        loadingView.addView(title, lp);

        TextView sub = new TextView(this);
        sub.setText("本地模型 · Qwen2.5-0.5B + 热梗 LoRA · 离线运行");
        sub.setTextColor(C_ON_SURFACE_VARIANT);
        sub.setTextSize(13);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        slp.topMargin = dp(6);
        loadingView.addView(sub, slp);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        progressBar.setProgressTintList(ColorStateList.valueOf(C_PRIMARY));
        progressBar.setProgressBackgroundTintList(ColorStateList.valueOf(C_PRIMARY_CONTAINER));
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(dp(220), dp(6));
        plp.topMargin = dp(30);
        loadingView.addView(progressBar, plp);

        loadingText = new TextView(this);
        loadingText.setText("准备中…");
        loadingText.setTextColor(C_ON_SURFACE_VARIANT);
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
        if (user) {
            // M3：主色填充、右下角小圆角（4dp）
            b.col.setBackground(radii(C_PRIMARY, 20, 20, 4, 20));
        } else {
            // M3：surfaceContainerHigh、左下角小圆角（4dp）
            b.col.setBackground(radii(C_SURFACE_HIGH, 20, 20, 20, 4));
        }
        b.col.setPadding(dp(14), dp(10), dp(14), dp(10));

        b.text = new TextView(this);
        b.text.setTextSize(15);
        b.text.setLineSpacing(0, 1.25f);
        b.col.addView(b.text);
        return b;
    }

    private void appendToRow(LinearLayout row, Bubble b) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(4);
        lp.bottomMargin = dp(4);
        row.addView(b.col, lp);
    }

    private LinearLayout newRow(boolean user) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (getResources().getDisplayMetrics().widthPixels * 0.16);
        if (user) {
            row.setGravity(Gravity.END);
            row.setPadding(pad, 0, 0, 0);
        } else {
            row.setGravity(Gravity.START);
            row.setPadding(0, 0, pad, 0);
        }
        return row;
    }

    private View addMessage(boolean user, String text) {
        LinearLayout row = newRow(user);
        Bubble b = newBubble(user);
        if (user) {
            b.text.setTextColor(C_ON_PRIMARY);
            b.text.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
            b.text.setText(text);
        } else {
            b.text.setTextColor(C_ON_SURFACE);
            renderAssistant(b, text);
        }
        appendToRow(row, b);
        msgBox.addView(row, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        scrollToBottom();
        return row;
    }

    private void addAssistantMessage(String text, boolean typing) {
        LinearLayout row = newRow(false);
        Bubble b = newBubble(false);
        b.text.setTextColor(C_ON_SURFACE);
        if (typing) {
            b.text.setText("对方正在输入…");
            b.text.setTextColor(C_ON_SURFACE_VARIANT);
            b.text.setTypeface(Typeface.DEFAULT, Typeface.ITALIC);
        } else {
            renderAssistant(b, text);
        }
        appendToRow(row, b);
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

        if (name != null && b.stickerName == null) {
            String id = nameToId.get(name);
            Bitmap bm = loadSticker(id);
            if (bm != null) {
                b.stickerName = name;
                b.img = new ImageView(MainActivity.this);
                b.img.setImageBitmap(bm);
                b.img.setScaleType(ImageView.ScaleType.FIT_CENTER);
                b.img.setBackground(round(C_SURFACE_HIGHEST, 14));
                b.img.setClipToOutline(true);
                LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(124), dp(124));
                ilp.topMargin = dp(8);
                b.col.addView(b.img, ilp);

                b.cap = new TextView(MainActivity.this);
                b.cap.setText("表情包 · " + name);
                b.cap.setTextColor(C_ON_SURFACE_VARIANT);
                b.cap.setTextSize(11);
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                clp.topMargin = dp(4);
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
        sendBtn.setAlpha(0.38f);
        input.setText("");
        addMessage(true, q);

        LinearLayout row = newRow(false);
        final Bubble b = newBubble(false);
        b.text.setTextColor(C_ON_SURFACE_VARIANT);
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
                                                b.text.setTextColor(C_ON_SURFACE);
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
                            b.text.setTextColor(C_ON_SURFACE);
                            if (result == null || result.length() == 0) {
                                b.raw = FALLBACK;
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
        } else if (!new File(wwwDir, SYS_PROMPT_FILE).exists()) {
            copyAssetDir("www", wwwDir);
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
        c.setRequestProperty("User-Agent", "MemeAI-Android/4.1");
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

    // ======================= “关于”对话框（M3 28dp 圆角） =======================

    private TextView tv(String s, int color, float sp) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextColor(color);
        t.setTextSize(sp);
        return t;
    }

    private TextView sectionTitle(String s) {
        TextView t = tv(s, C_ON_SURFACE, 15);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = dp(18);
        lp.bottomMargin = dp(8);
        t.setLayoutParams(lp);
        return t;
    }

    private void showAbout() {
        final Dialog dlg = new Dialog(this);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(round(C_SURFACE_HIGH, 28));
        box.setPadding(dp(24), dp(22), dp(24), dp(16));

        TextView dTitle = tv("关于热梗 AI", C_ON_SURFACE, 21);
        dTitle.setTypeface(Typeface.DEFAULT_BOLD);
        box.addView(dTitle);
        TextView dSub = tv("Qwen2.5-0.5B + 热梗 LoRA · 手机本地离线推理", C_ON_SURFACE_VARIANT, 13);
        dSub.setPadding(0, dp(4), 0, 0);
        box.addView(dSub);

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
                card.setBackground(round(C_SURFACE_LOW, 16));
                card.setPadding(dp(8), dp(12), dp(8), dp(10));
                TextView num = tv(stats[idx][0], C_PRIMARY, 21);
                num.setTypeface(Typeface.DEFAULT_BOLD);
                num.setGravity(Gravity.CENTER);
                TextView lab = tv(stats[idx][1], C_ON_SURFACE_VARIANT, 11.5f);
                lab.setGravity(Gravity.CENTER);
                card.addView(num);
                card.addView(lab);
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                clp.leftMargin = dp(4); clp.rightMargin = dp(4); clp.topMargin = dp(8);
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
        tbox.setBackground(round(C_SURFACE_LOW, 16));
        tbox.setPadding(dp(12), dp(8), dp(12), dp(10));
        tbox.addView(tableRow(new String[]{"模型", "密度", "含梗", "观感"}, C_ON_SURFACE_VARIANT, false, false));
        for (int i = 0; i < table.length; i++) {
            tbox.addView(tableRow(table[i], C_ON_SURFACE, true, i == 3));
        }
        TextView note = tv("密度单位：次 / 100 字，语料端基准 2.04；完整对比见仓库 README。", C_ON_SURFACE_VARIANT, 11.5f);
        note.setPadding(0, dp(6), 0, 0);
        tbox.addView(note);
        box.addView(tbox);

        // 怎么做的
        box.addView(sectionTitle("怎么做的（三步）"));
        TextView how = tv("· 语料：55 条热梗词典 + 100 段手工对话，扩写成 2290 段、23.4 万字。\n"
                + "· 表情包：模型只输出 [表情:笑死] 这样的短占位符，由代码换成真实图片。\n"
                + "· 训练：① 1.46M 字符级小 GPT 从零训；② Qwen2.5-0.5B-Instruct 做 LoRA。", C_ON_SURFACE, 13);
        how.setLineSpacing(0, 1.4f);
        box.addView(how);

        // 表情包墙：3 列
        box.addView(sectionTitle("表情包墙（模型能发的 12 个）"));
        GridLayout grid = new GridLayout(this);
        grid.setColumnCount(3);
        for (int i = 0; i < STICKER_NAMES.length; i++) {
            LinearLayout cell = new LinearLayout(this);
            cell.setOrientation(LinearLayout.VERTICAL);
            cell.setGravity(Gravity.CENTER_HORIZONTAL);
            cell.setBackground(round(C_SURFACE_LOW, 16));
            cell.setPadding(dp(6), dp(6), dp(6), dp(6));
            ImageView iv = new ImageView(this);
            Bitmap bm = loadSticker(STICKER_IDS[i]);
            if (bm != null) iv.setImageBitmap(bm);
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            iv.setBackground(round(C_SURFACE_HIGHEST, 12));
            iv.setClipToOutline(true);
            cell.addView(iv, new LinearLayout.LayoutParams(dp(72), dp(72)));
            TextView n = tv(STICKER_NAMES[i], C_PRIMARY, 12);
            n.setTypeface(Typeface.DEFAULT_BOLD);
            n.setGravity(Gravity.CENTER);
            n.setPadding(0, dp(4), 0, 0);
            cell.addView(n);
            TextView ds = tv(STICKER_DESCS[i], C_ON_SURFACE_VARIANT, 10);
            ds.setGravity(Gravity.CENTER);
            ds.setSingleLine(true);
            cell.addView(ds);
            GridLayout.LayoutParams glp = new GridLayout.LayoutParams();
            glp.width = 0;
            glp.columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f);
            glp.leftMargin = dp(3); glp.rightMargin = dp(3); glp.topMargin = dp(8);
            grid.addView(cell, glp);
        }
        box.addView(grid);

        TextView foot = tv("github.com/frank-bonus18/meme-ai\n表情包图片来自网络，仅作演示", C_ON_SURFACE_VARIANT, 11.5f);
        foot.setGravity(Gravity.CENTER);
        foot.setPadding(0, dp(16), 0, 0);
        box.addView(foot);

        // M3 Filled Tonal Button：知道了
        TextView ok = tv("知道了", C_ON_SECONDARY_CONTAINER, 14);
        ok.setTypeface(Typeface.DEFAULT_BOLD);
        ok.setGravity(Gravity.CENTER);
        ok.setPadding(dp(22), dp(11), dp(22), dp(11));
        ok.setBackground(round(C_SECONDARY_CONTAINER, 999));
        ok.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                dlg.dismiss();
            }
        });
        LinearLayout.LayoutParams okLp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        okLp.topMargin = dp(18);
        LinearLayout okRow = new LinearLayout(this);
        okRow.setOrientation(LinearLayout.HORIZONTAL);
        okRow.setGravity(Gravity.END);
        okRow.addView(ok, okLp);
        box.addView(okRow);

        ScrollView sv = new ScrollView(this);
        sv.setVerticalScrollBarEnabled(false);
        sv.addView(box, new ScrollView.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sv.setBackground(round(C_SURFACE_HIGH, 28));

        // 外面套一层透明留白，让对话框离屏幕边缘有 24dp 的“浮起”感
        FrameLayout wrap = new FrameLayout(this);
        wrap.setPadding(dp(20), dp(16), dp(20), dp(16));
        wrap.addView(sv, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        dlg.setContentView(wrap);
        Window w = dlg.getWindow();
        if (w != null) {
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            int sh = getResources().getDisplayMetrics().heightPixels;
            int sw = getResources().getDisplayMetrics().widthPixels;
            w.setLayout(sw, (int) (sh * 0.86));
            w.setGravity(Gravity.CENTER);
        }
        dlg.show();
    }

    private LinearLayout tableRow(String[] cells, int color, boolean body, boolean highlight) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(7), 0, dp(7));
        float[] weights = {1.35f, 0.55f, 0.55f, 1.7f};
        for (int i = 0; i < cells.length; i++) {
            TextView c = new TextView(this);
            c.setText(cells[i]);
            c.setTextSize(12);
            if (body && highlight) {
                c.setTextColor(C_PRIMARY);
                c.setTypeface(Typeface.DEFAULT_BOLD);
            } else if (body) {
                c.setTextColor(color);
            } else {
                c.setTextColor(color);
            }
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
