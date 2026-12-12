package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

import static com.rusefi.ui.llm.ChatGptClient.object;
import static com.rusefi.ui.llm.ChatGptClient.string;

/**
 * One API connection as the user configured it: provider, display name, server address, optional model names and,
 * for Ollama, the context window. Immutable; {@link #create} validates what the connection dialog collected.
 */
final class ApiConnection {
    static final int DEFAULT_OLLAMA_CONTEXT = 32768;
    static final int MAX_MODELS = 20;

    final LlmProvider provider;
    final String name;
    /** Normalized: no trailing slash; never empty. */
    final String baseUrl;
    /** Model names the user typed; listed even when the server cannot list its models. */
    final List<String> models;
    /** Ollama's num_ctx; 0 for other providers. */
    final int contextLength;
    /** Empty when the provider takes no key or it was signed out. */
    final String apiKey;

    private ApiConnection(LlmProvider provider, String name, String baseUrl, List<String> models, int contextLength,
                          String apiKey) {
        this.provider = provider;
        this.name = name;
        this.baseUrl = baseUrl;
        this.models = Collections.unmodifiableList(models);
        this.contextLength = contextLength;
        this.apiKey = apiKey;
    }

    /**
     * @param modelsText    comma- or line-separated model names, may be empty
     * @param contextLength Ollama context window in tokens; 0 selects the default
     */
    static ApiConnection create(LlmProvider provider, String name, String baseUrl, String modelsText, int contextLength,
                                String apiKey) throws IOException {
        if (provider == null || provider == LlmProvider.CHATGPT) {
            throw new IOException("Choose an AI provider.");
        }
        String label = name == null ? "" : name.trim();
        if (label.isEmpty()) { label = provider.displayName; }
        if (label.length() > 60 || hasControl(label)) {
            throw new IOException("The connection name must be at most 60 characters.");
        }
        String key = apiKey == null ? "" : apiKey.trim();
        if (key.length() > 512 || key.chars().anyMatch(c -> c <= ' ' || c == 0x7f)) {
            // also keeps line breaks out of request headers
            throw new IOException("The API key contains spaces or line breaks. Copy it again from the provider's page.");
        }
        if (provider.keyMode == LlmProvider.KeyMode.NONE) { key = ""; }
        String url = normalizeBaseUrl(provider, baseUrl);
        if (!key.isEmpty() && url.startsWith("http://") && !isLoopback(host(url))) {
            throw new IOException("Use an https:// address to send an API key to another computer.");
        }
        List<String> names = new ArrayList<>();
        if (modelsText != null) {
            for (String model : modelsText.split("[,\\n]")) {
                String trimmed = model.trim();
                if (trimmed.isEmpty() || names.contains(trimmed)) { continue; }
                if (trimmed.length() > 200 || trimmed.chars().anyMatch(c -> c <= ' ')) {
                    throw new IOException("Model names cannot contain spaces: " + shorten(trimmed));
                }
                names.add(trimmed);
            }
        }
        if (names.size() > MAX_MODELS) {
            throw new IOException("Enter at most " + MAX_MODELS + " model names.");
        }
        int context = 0;
        if (provider == LlmProvider.OLLAMA) {
            context = contextLength == 0 ? DEFAULT_OLLAMA_CONTEXT : contextLength;
            if (context < 2048 || context > 1048576) {
                throw new IOException("The context window must be between 2048 and 1048576 tokens.");
            }
        }
        return new ApiConnection(provider, label, url, names, context, key);
    }

    /** A saved connection; anything this version cannot use is refused rather than guessed. */
    static ApiConnection fromJson(JSONObject json) throws IOException {
        LlmProvider provider = LlmProvider.fromId(string(json, "provider"));
        if (provider == null || provider == LlmProvider.CHATGPT) {
            throw new IOException("Unsupported AI provider in the saved connection.");
        }
        StringBuilder models = new StringBuilder();
        if (json.get("models") instanceof JSONArray) {
            for (Object model : (JSONArray) json.get("models")) {
                if (model instanceof String) { models.append(model).append('\n'); }
            }
        }
        int context = json.get("context_length") instanceof Number ? ((Number) json.get("context_length")).intValue() : 0;
        return create(provider, string(json, "label"), string(json, "base_url"), models.toString(), context,
                string(json, "api_key"));
    }

    @SuppressWarnings("unchecked")
    JSONObject toJson() {
        JSONArray models = new JSONArray();
        models.addAll(this.models);
        JSONObject json = object("provider", provider.id, "label", name, "base_url", baseUrl, "models", models);
        if (contextLength > 0) { json.put("context_length", contextLength); }
        if (!apiKey.isEmpty()) { json.put("api_key", apiKey); }
        return json;
    }

    ApiConnection withKey(String key) {
        return new ApiConnection(provider, name, baseUrl, new ArrayList<>(models), contextLength, key);
    }

    boolean hasUsableKey() {
        return provider.keyMode != LlmProvider.KeyMode.REQUIRED || !apiKey.isEmpty();
    }

    static String normalizeBaseUrl(LlmProvider provider, String baseUrl) throws IOException {
        String url = baseUrl == null ? "" : baseUrl.trim();
        if (!provider.baseUrlEditable || url.isEmpty()) {
            if (provider.defaultBaseUrl == null) {
                throw new IOException("Enter the server's address, for example http://localhost:1234/v1");
            }
            if (!provider.baseUrlEditable) { return provider.defaultBaseUrl; }
            url = provider.defaultBaseUrl;
        }
        if (!url.contains("://")) { url = "http://" + url; }
        while (url.endsWith("/")) { url = url.substring(0, url.length() - 1); }
        if (provider == LlmProvider.OLLAMA) {
            // people paste the address of Ollama's OpenAI-compatible or native API; the backend adds /api itself
            for (String suffix : new String[]{"/api", "/v1"}) {
                if (url.toLowerCase(Locale.ROOT).endsWith(suffix)) { url = url.substring(0, url.length() - suffix.length()); }
            }
        }
        URI uri;
        try {
            uri = new URI(url);
        } catch (Exception e) {
            throw new IOException("The server address is not a valid URL: " + shorten(url));
        }
        String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        if (!("http".equals(scheme) || "https".equals(scheme)) || uri.getHost() == null || uri.getHost().isEmpty()
                || uri.getRawUserInfo() != null || uri.getRawQuery() != null || uri.getRawFragment() != null) {
            throw new IOException("Enter an http:// or https:// server address without a user name or query: " + shorten(url));
        }
        return url;
    }

    /** host[:port] of a URL, or empty. */
    static String host(String url) {
        if (url == null) { return ""; }
        try {
            URI uri = new URI(url);
            if (uri.getHost() == null) { return ""; }
            return uri.getHost() + (uri.getPort() == -1 ? "" : ":" + uri.getPort());
        } catch (Exception e) {
            return "";
        }
    }

    static boolean isLoopback(String hostAndPort) {
        String host = hostAndPort.toLowerCase(Locale.ROOT);
        if (host.startsWith("[")) {
            host = host.substring(1, Math.max(1, host.indexOf(']')));
        } else if (host.indexOf(':') == host.lastIndexOf(':') && host.contains(":")) {
            host = host.substring(0, host.indexOf(':'));
        }
        return "localhost".equals(host) || "::1".equals(host) || host.matches("127(\\.\\d{1,3}){3}");
    }

    private static boolean hasControl(String text) {
        return text.chars().anyMatch(c -> c < ' ' || c == 0x7f);
    }

    private static String shorten(String text) {
        return text.length() > 80 ? text.substring(0, 80) + "..." : text;
    }
}
