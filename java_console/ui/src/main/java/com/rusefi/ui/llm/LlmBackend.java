package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.security.SecureRandom;
import java.util.List;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/**
 * One API connection's models and replies. [tag:llm_canonical_history] Conversation history is kept, saved and
 * resumed in the OpenAI Responses item format whatever the provider: user messages ({@code role: user}, text or
 * {@code input_text}/{@code input_image} parts), assistant {@code message} items with {@code output_text} parts,
 * {@code function_call} and {@code function_call_output} items. Each backend translates that history to its own
 * request format and returns its reply as such items, so {@link ChatGptAgent}, {@link Attachment} and the session
 * store stay provider-neutral. Provider-only data (e.g. Gemini thought signatures) rides along in extra fields of
 * those items; a saved conversation belongs to one connection and so is only ever replayed to its own provider.
 */
interface LlmBackend {
    int MAX_TEXT = 256 * 1024;
    int MAX_ITEMS = 256;
    int MAX_EVENT = 4 * 1024 * 1024;

    List<Model> models(Cancellation cancellation) throws Exception;

    /** Returns only after the reply completed; callers must not keep partial replies. */
    Response respond(String model, JSONArray history, JSONArray tools, String instructions, Consumer<String> delta,
                     Cancellation cancellation) throws Exception;

    static LlmBackend create(ApiConnection connection, ApiHttp.Http http) {
        switch (connection.provider) {
            case ANTHROPIC: return new AnthropicBackend(connection, http);
            case GEMINI: return new GeminiBackend(connection, http);
            case OPENAI: return new OpenAiResponsesBackend(connection, http);
            case OLLAMA: return new OllamaBackend(connection, http);
            case OPENAI_COMPATIBLE: return new ChatCompletionsBackend(connection, http);
            default: throw new IllegalArgumentException("Not an API provider: " + connection.provider);
        }
    }

    // ---- canonical history -------------------------------------------------------------------------------------

    enum Kind {USER, ASSISTANT, FUNCTION_CALL, FUNCTION_OUTPUT, OTHER}

    static Kind kind(Object item) {
        if (!(item instanceof JSONObject)) { return Kind.OTHER; }
        JSONObject object = (JSONObject) item;
        String type = string(object, "type");
        if ("function_call".equals(type)) { return Kind.FUNCTION_CALL; }
        if ("function_call_output".equals(type)) { return Kind.FUNCTION_OUTPUT; }
        if (type.isEmpty() || "message".equals(type)) {
            String role = string(object, "role");
            if ("user".equals(role)) { return Kind.USER; }
            if ("assistant".equals(role)) { return Kind.ASSISTANT; }
        }
        // e.g. ChatGPT reasoning items: opaque, only meaningful to the Responses API
        return Kind.OTHER;
    }

    /** All text of a message: its string content, or its text parts joined. */
    static String text(JSONObject message) {
        Object content = message.get("content");
        if (content instanceof String) { return (String) content; }
        StringBuilder text = new StringBuilder();
        if (content instanceof JSONArray) {
            for (Object part : (JSONArray) content) {
                if (!(part instanceof JSONObject)) { continue; }
                JSONObject object = (JSONObject) part;
                String type = string(object, "type");
                if ("input_text".equals(type) || "output_text".equals(type) || "text".equals(type)) {
                    text.append(string(object, "text"));
                } else if ("refusal".equals(type)) {
                    text.append(string(object, "refusal"));
                }
            }
        }
        return text.toString();
    }

    /** The data URLs of a user message's pictures, in order. */
    @SuppressWarnings("unchecked")
    static JSONArray images(JSONObject message) {
        JSONArray result = new JSONArray();
        if (message.get("content") instanceof JSONArray) {
            for (Object part : (JSONArray) message.get("content")) {
                if (part instanceof JSONObject && "input_image".equals(((JSONObject) part).get("type"))) {
                    result.add(string((JSONObject) part, "image_url"));
                }
            }
        }
        return result;
    }

    /** {media type, base64 data} of a {@code data:} URL. */
    static String[] dataUrl(String url) throws IOException {
        int comma = url.indexOf(',');
        if (!url.startsWith("data:") || comma < 0 || !url.substring(0, comma).endsWith(";base64")) {
            throw new IOException("Attached picture could not be sent.");
        }
        return new String[]{url.substring(5, comma - ";base64".length()), url.substring(comma + 1)};
    }

    /** The JSON object a tool returned, for providers that want an object rather than text. */
    static JSONObject outputObject(String output) {
        try {
            return parseObject(output);
        } catch (IOException e) {
            return object("output", output);
        }
    }

    /** A function call's arguments as an object; malformed arguments become an empty object. */
    static JSONObject argumentsObject(JSONObject call) {
        try {
            return parseObject(string(call, "arguments"));
        } catch (IOException e) {
            return new JSONObject();
        }
    }

    @SuppressWarnings("unchecked")
    static JSONObject assistantMessage(String text) {
        JSONArray content = new JSONArray();
        content.add(object("type", "output_text", "text", text));
        return object("type", "message", "role", "assistant", "content", content);
    }

    static JSONObject functionCall(String callId, String name, String arguments) {
        return object("type", "function_call", "call_id", callId, "name", name, "arguments", arguments);
    }

    /** A call ID for providers that do not number their tool calls. */
    static String newCallId(String prefix) {
        byte[] bytes = new byte[12];
        new SecureRandom().nextBytes(bytes);
        StringBuilder id = new StringBuilder(prefix);
        for (byte b : bytes) { id.append(String.format("%02x", b)); }
        return id.toString();
    }

    /** {@code [tag:llm_canonical_history]} tool definitions: {type: function, name, description, parameters}. */
    static String toolName(JSONObject tool) { return string(tool, "name"); }

    static JSONObject toolParameters(JSONObject tool) {
        return tool.get("parameters") instanceof JSONObject ? (JSONObject) tool.get("parameters")
                : object("type", "object", "properties", new JSONObject());
    }

    /** A provider's error message for display: one line, at most 300 characters. */
    static String shorten(String message) {
        String clean = message.replaceAll("[\\p{Cntrl}]+", " ").trim();
        return clean.length() > 300 ? clean.substring(0, 300) + "..." : clean;
    }

    // ---- streams ----------------------------------------------------------------------------------------------

    /** Handles one server-sent event; returns true when the reply is complete. */
    interface EventHandler {
        boolean handle(String event, String data) throws Exception;
    }

    /**
     * Reads server-sent events until the handler reports completion. A stream that ends first is an error: the
     * reply is partial.
     */
    static void readEvents(Reader input, String service, Cancellation cancellation, EventHandler handler) throws Exception {
        BufferedReader reader = new BufferedReader(input);
        StringBuilder data = new StringBuilder();
        String event = "";
        String line;
        while ((line = reader.readLine()) != null) {
            cancellation.check();
            if (line.isEmpty()) {
                if (data.length() > 0) {
                    String payload = data.toString();
                    data.setLength(0);
                    if (handler.handle(event, payload)) { return; }
                }
                event = "";
            } else if (line.startsWith("event:")) {
                event = line.substring(6).trim();
            } else if (line.startsWith("data:")) {
                String value = line.substring(5);
                if (value.startsWith(" ")) { value = value.substring(1); }
                if (data.length() > 0) { data.append('\n'); }
                data.append(value);
                if (data.length() > MAX_EVENT) { throw new IOException(service + " stream event exceeded the size limit."); }
            }
        }
        if (data.length() > 0 && handler.handle(event, data.toString())) { return; }
        cancellation.check();
        throw new IOException("Connection to " + service + " ended before the reply was complete; the partial reply was not saved.");
    }

    /** Collects streamed text, bounded, and forwards it to the transcript. */
    final class TextCollector {
        private final StringBuilder all = new StringBuilder();
        private final StringBuilder pending = new StringBuilder();
        private final Consumer<String> delta;
        private final String service;

        TextCollector(Consumer<String> delta, String service) {
            this.delta = delta;
            this.service = service;
        }

        void add(String text) throws IOException {
            if (text.isEmpty()) { return; }
            all.append(text);
            pending.append(text);
            if (all.length() > MAX_TEXT) { throw new IOException(service + " reply exceeded the text limit."); }
            delta.accept(text);
        }

        /** Text since the last call, then empty. */
        String take() {
            String text = pending.toString();
            pending.setLength(0);
            return text;
        }

        String all() { return all.toString(); }
    }

    /** Output items in order, bounded. Text is flushed as a message before each tool call. */
    final class OutputBuilder {
        final JSONArray items = new JSONArray();
        private final String service;

        OutputBuilder(String service) { this.service = service; }

        @SuppressWarnings("unchecked")
        void add(JSONObject item) throws IOException {
            if (items.size() >= MAX_ITEMS) { throw new IOException(service + " returned too many reply items."); }
            items.add(item);
        }

        void flushText(TextCollector text) throws IOException {
            String pending = text.take();
            if (!pending.isEmpty()) { add(assistantMessage(pending)); }
        }
    }
}
