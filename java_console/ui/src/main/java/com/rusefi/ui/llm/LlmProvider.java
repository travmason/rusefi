package com.rusefi.ui.llm;

/**
 * The AI services the troubleshooting assistant can use. ChatGPT signs in with the user's ChatGPT plan in the
 * browser; the others are API connections the user adds with a key or a server address.
 */
public enum LlmProvider {
    CHATGPT("chatgpt", "ChatGPT", "OpenAI", KeyMode.NONE, null, false, null, 120),
    ANTHROPIC("anthropic", "Anthropic Claude", "Anthropic", KeyMode.REQUIRED, "https://api.anthropic.com/v1", false,
            "https://console.anthropic.com/settings/keys", 120),
    GEMINI("gemini", "Google Gemini", "Google", KeyMode.REQUIRED, "https://generativelanguage.googleapis.com/v1beta", false,
            "https://aistudio.google.com/apikey", 120),
    OPENAI("openai", "OpenAI API", "OpenAI", KeyMode.REQUIRED, "https://api.openai.com/v1", false,
            "https://platform.openai.com/api-keys", 120),
    // local models answer slowly, especially while the model loads
    OLLAMA("ollama", "Ollama", null, KeyMode.NONE, "http://localhost:11434", true, "https://ollama.com/download", 600),
    OPENAI_COMPATIBLE("openai_compatible", "OpenAI-compatible server", null, KeyMode.OPTIONAL, null, true, null, 600);

    enum KeyMode {NONE, OPTIONAL, REQUIRED}

    /** Stored in the account file; never change. */
    final String id;
    final String displayName;
    /** Who receives the conversation, for the privacy note; null when it is the configured server. */
    private final String recipient;
    final KeyMode keyMode;
    final String defaultBaseUrl;
    final boolean baseUrlEditable;
    /** Where the user gets a key, or the software, for the connection dialog; null when there is none. */
    final String setupPage;
    /** Cancellation deadline of one troubleshooting turn. */
    final int turnSeconds;

    LlmProvider(String id, String displayName, String recipient, KeyMode keyMode, String defaultBaseUrl,
                boolean baseUrlEditable, String setupPage, int turnSeconds) {
        this.id = id;
        this.displayName = displayName;
        this.recipient = recipient;
        this.keyMode = keyMode;
        this.defaultBaseUrl = defaultBaseUrl;
        this.baseUrlEditable = baseUrlEditable;
        this.setupPage = setupPage;
        this.turnSeconds = turnSeconds;
    }

    /** The providers added as API connections, in the order the connection dialog offers them. */
    static LlmProvider[] apiProviders() {
        return new LlmProvider[]{ANTHROPIC, GEMINI, OPENAI, OLLAMA, OPENAI_COMPATIBLE};
    }

    static LlmProvider fromId(String id) {
        for (LlmProvider provider : values()) {
            if (provider.id.equals(id)) { return provider; }
        }
        return null;
    }

    /** Who the conversation goes to: a company, or the server at {@code baseUrl}. */
    String recipient(String baseUrl) {
        if (recipient != null) { return recipient; }
        String host = ApiConnection.host(baseUrl);
        return this == OLLAMA ? "your Ollama server" + (host.isEmpty() ? "" : " at " + host)
                : host.isEmpty() ? "the configured server" : host;
    }

    @Override public String toString() { return displayName; }
}
