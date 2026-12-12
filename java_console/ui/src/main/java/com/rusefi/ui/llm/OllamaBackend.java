package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/**
 * A local or LAN Ollama server through its native chat API, which, unlike its OpenAI-compatible one, takes the
 * context window per request: the instructions and tool definitions alone outgrow Ollama's small default window,
 * which it would otherwise truncate without telling anyone.
 */
@SuppressWarnings("unchecked") // json-simple exposes raw collections.
final class OllamaBackend implements LlmBackend {
    static final String SERVICE = "Ollama";
    private final ApiConnection connection;
    private final ApiHttp.Http http;

    OllamaBackend(ApiConnection connection, ApiHttp.Http http) {
        this.connection = connection;
        this.http = http;
    }

    private ApiHttp.Request request(String method, String path, String body) {
        ApiHttp.Request request = new ApiHttp.Request(method, connection.baseUrl + path, body, SERVICE);
        // the first request loads the model into memory, which can take minutes
        request.readTimeoutMillis = 300_000;
        return request;
    }

    @Override public List<Model> models(Cancellation cancellation) throws Exception {
        JSONObject result = ApiHttp.json(http, request("GET", "/api/tags", null), cancellation);
        if (!(result.get("models") instanceof JSONArray)) {
            throw new IOException(SERVICE + " returned an unsupported model list.");
        }
        List<Model> models = new ArrayList<>();
        for (Object item : (JSONArray) result.get("models")) {
            String name = item instanceof JSONObject ? string((JSONObject) item, "name") : "";
            if (!name.isEmpty() && !name.toLowerCase(Locale.ROOT).contains("embed")) { models.add(new Model(name, name)); }
        }
        if (models.isEmpty()) {
            throw new IOException("Ollama has no models yet. Download one with tool support, e.g. \"ollama pull qwen3\".");
        }
        return models;
    }

    @Override public Response respond(String model, JSONArray history, JSONArray tools, String instructions,
                                      Consumer<String> delta, Cancellation cancellation) throws Exception {
        JSONObject body = requestBody(model, history, tools, instructions, connection.contextLength);
        try (Reader reader = http.request(request("POST", "/api/chat", body.toJSONString()), cancellation)) {
            return readStream(reader, delta, cancellation);
        }
    }

    static JSONObject requestBody(String model, JSONArray history, JSONArray tools, String instructions, int contextLength)
            throws IOException {
        JSONArray definitions = new JSONArray();
        for (Object item : tools) {
            JSONObject tool = (JSONObject) item;
            definitions.add(object("type", "function", "function", object("name", LlmBackend.toolName(tool),
                    "description", string(tool, "description"), "parameters", LlmBackend.toolParameters(tool))));
        }
        JSONObject body = object("model", model, "messages", messages(history, instructions), "stream", true,
                "options", object("num_ctx", contextLength));
        if (!definitions.isEmpty()) { body.put("tools", definitions); }
        return body;
    }

    /** {@code [tag:llm_canonical_history]} items as Ollama chat messages. */
    static JSONArray messages(JSONArray history, String instructions) throws IOException {
        JSONArray messages = new JSONArray();
        messages.add(object("role", "system", "content", instructions));
        for (Object item : history) {
            JSONObject object = item instanceof JSONObject ? (JSONObject) item : null;
            switch (LlmBackend.kind(item)) {
                case USER: {
                    JSONObject message = object("role", "user", "content", LlmBackend.text(object));
                    JSONArray images = new JSONArray();
                    for (Object url : LlmBackend.images(object)) { images.add(LlmBackend.dataUrl((String) url)[1]); }
                    if (!images.isEmpty()) { message.put("images", images); }
                    messages.add(message);
                    break;
                }
                case ASSISTANT:
                    messages.add(object("role", "assistant", "content", LlmBackend.text(object)));
                    break;
                case FUNCTION_CALL: {
                    JSONObject last = (JSONObject) messages.get(messages.size() - 1);
                    if (!"assistant".equals(last.get("role"))) {
                        last = object("role", "assistant", "content", "");
                        messages.add(last);
                    }
                    if (!(last.get("tool_calls") instanceof JSONArray)) { last.put("tool_calls", new JSONArray()); }
                    ((JSONArray) last.get("tool_calls")).add(object("function",
                            object("name", string(object, "name"), "arguments", LlmBackend.argumentsObject(object))));
                    break;
                }
                case FUNCTION_OUTPUT:
                    messages.add(object("role", "tool", "content", string(object, "output"),
                            "tool_name", toolName(history, string(object, "call_id"))));
                    break;
                default:
                    break;
            }
        }
        return messages;
    }

    private static String toolName(JSONArray history, String callId) {
        for (Object item : history) {
            if (LlmBackend.kind(item) == Kind.FUNCTION_CALL && callId.equals(((JSONObject) item).get("call_id"))) {
                return string((JSONObject) item, "name");
            }
        }
        return "";
    }

    /** Reads one streamed (one JSON object per line) reply; package-private for tests. */
    static Response readStream(Reader input, Consumer<String> delta, Cancellation cancellation) throws Exception {
        TextCollector text = new TextCollector(delta, SERVICE);
        OutputBuilder output = new OutputBuilder(SERVICE);
        BufferedReader reader = new BufferedReader(input);
        String line;
        while ((line = reader.readLine()) != null) {
            cancellation.check();
            if (line.trim().isEmpty()) { continue; }
            if (line.length() > MAX_EVENT) { throw new IOException(SERVICE + " stream event exceeded the size limit."); }
            JSONObject json = parseObject(line);
            if (json.get("error") != null) {
                throw new IOException(SERVICE + " reply failed: " + LlmBackend.shorten(String.valueOf(json.get("error")))
                        + "; the partial reply was not saved.");
            }
            JSONObject message = json.get("message") instanceof JSONObject ? (JSONObject) json.get("message") : new JSONObject();
            text.add(string(message, "content"));
            if (message.get("tool_calls") instanceof JSONArray) {
                output.flushText(text);
                for (Object item : (JSONArray) message.get("tool_calls")) {
                    if (!(item instanceof JSONObject)) { continue; }
                    JSONObject call = (JSONObject) item;
                    JSONObject function = call.get("function") instanceof JSONObject ? (JSONObject) call.get("function") : new JSONObject();
                    Object arguments = function.get("arguments");
                    String id = string(call, "id");
                    output.add(LlmBackend.functionCall(id.isEmpty() ? LlmBackend.newCallId("ollama_") : id,
                            string(function, "name"), arguments instanceof JSONObject ? ((JSONObject) arguments).toJSONString()
                                    : arguments instanceof String ? (String) arguments : "{}"));
                }
            }
            if (Boolean.TRUE.equals(json.get("done"))) {
                if ("length".equals(string(json, "done_reason"))) {
                    throw new IOException(SERVICE + " reply reached its length limit; the partial reply was not saved. "
                            + "Ask a narrower question or raise the context window.");
                }
                output.flushText(text);
                if (output.items.isEmpty()) {
                    throw new IOException(SERVICE + " completed without a reply.");
                }
                return new Response(text.all(), output.items);
            }
        }
        cancellation.check();
        throw new IOException("Connection to " + SERVICE + " ended before the reply was complete; the partial reply was not saved.");
    }
}
