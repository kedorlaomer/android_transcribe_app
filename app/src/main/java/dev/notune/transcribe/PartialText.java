package dev.notune.transcribe;

/**
 * Text of a dictation transcribed while it is still being recorded (see
 * {@code src/early_runs.rs}). It grows in steps of up to 15 s of speech;
 * only its end is shown, so the newest words stay visible.
 */
final class PartialText {

    private PartialText() {}

    /** The last {@code maxChars} or so of {@code text}, cut at a word. */
    static String tail(String text, int maxChars) {
        text = text.trim();
        if (text.length() <= maxChars) return text;
        int start = text.length() - maxChars;
        int space = text.indexOf(' ', start);
        if (space >= 0 && space < text.length() - 1) start = space + 1;
        return "…" + text.substring(start);
    }
}
