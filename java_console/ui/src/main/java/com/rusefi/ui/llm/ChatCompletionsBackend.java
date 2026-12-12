package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/**
 * An OpenAI-compatible Chat Completions server (LM Studio, vLLM, llama.cpp, OpenRouter, Groq, Mistral and others):
 * streamed replies and function tools. The key is optional; model names the user typed are offered even when the
 * server cannot list its models.
 */
@SuppressWarnings("unchecked") // json-simple exposes raw collections.
final class ChatCompletionsBackend implements LlmBackend {
    private final ApiConnection connection;
    private final ApiHttp.Http http;
    private final String service;

    ChatCompletionsBackend(ApiConnection connection, ApiHttp.Http http) {
        this.connection = connection;
        this.http = http;
        String host = ApiConnection.host(connection.baseUrl);
        service = host.isEmpty() ? "The server" : host;
    }

    private ApiHttp.Request request(String method, String path, String body) {
        ApiHttp.Request request = new ApiHttp.Request(method, connection.baseUrl + path, body, service);
        request.readTimeoutMillis = 300_000;
        if (!connection.apiKey.isEmpty()) { request.header("Authorization", "Bearer " + connection.apiKey); }
        return request;
    }

    @Override public List<Model> models(Cancellation cancellation) throws Exception {
        List<Model> models = new ArrayList<>();
        for (String name : connection.models) { models.add(new Model(name, name)); }
        try {
            JSONObject result = ApiHttp.json(http, request("GET", "/models", null), cancellation);
            if (!(result.get("data") instanceof JSONArray)) {
                throw new IOException(service + " returned an unsupported model list.");
            }
            for (Object item : (JSONArray) result.get("data")) {
                String id = item instanceof JSONObject ? string((JSONObject) item, "id") : "";
                if (!id.isEmpty() && !connection.models.contains(id) && !id.toLowerCase(java.util.Locale.ROOT).contains("embed")) {
                    models.add(new Model(id, id));
                }
            }
        } catch (AuthRequiredException e) {
            throw e;
        } catch (IOException e) {
            // some servers do not list models: the typed names are enough
            if (models.isEmpty()) {
                throw new IOException(e.getMessage() + " If the server cannot list its models, enter model names in the connection.");
            }
        }
        return models;
    }

    @Override public Response respond(String model, JSONArray history, JSONArray tools, String instructions,
                                      Consumer<String> delta, Cancellation cancellation) throws Exception {
        JSONObject body = requestBody(model, history, tools, instructions);
        try (Reader reader = http.request(request("POST", "/chat/completions", body.toJSONString())
                .header("Accept", "text/event-stream"), cancellation)) {
            return readStream(reader, delta, cancellation, service);
        }
    }

    static JSONObject requestBody(String model, JSONArray history, JSONArray tools, String instructions) throws IOException {
        JSONArray definitions = new JSONArray();
        for (Object item : tools) {
            JSONObject tool = (JSONObject) item;
            definitions.add(object("type", "function", "function", object("name", LlmBackend.toolName(tool),
                    "description", string(tool, "description"), "parameters", LlmBackend.toolParameters(tool))));
        }
        JSONObject body = object("model", model, "messages", messages(history, instructions), "stream", true);
        if (!definitions.isEmpty()) { body.put("tools", definitions); }
        return body;
    }

    /** {@code [tag:llm_canonical_history]} items as chat messages, a reply's tool calls on its assistant message. */
    static JSONArray messages(JSONArray history, String instructions) throws IOException {
        JSONArray messages = new JSONArray();
        messages.add(object("role", "system", "content", instructions));
        for (Object item : history) {
            JSONObject object = item instanceof JSONObject ? (JSONObject) item : null;
            switch (LlmBackend.kind(item)) {
                case USER: {
                    JSONArray images = LlmBackend.images(object);
                    if (images.isEmpty()) {
                        messages.add(object("role", "user", "content", LlmBackend.text(object)));
                    } else {
                        JSONArray parts = new JSONArray();
                        parts.add(object("type", "text", "text", LlmBackend.text(object)));
                        for (Object url : images) {
                            parts.add(object("type", "image_url", "image_url", object("url", url)));
                        }
                        messages.add(object("role", "user", "content", parts));
                    }
                    break;
                }
                case ASSISTANT:
                    messages.add(object("role", "assistant", "content", LlmBackend.text(object)));
                    break;
                case FUNCTION_CALL: {
                    JSONObject call = object("id", string(object, "call_id"), "type", "function",
                            "function", object("name", string(object, "name"), "arguments", string(object, "arguments")));
                    lastAssistant(messages).add(call);
                    break;
                }
                case FUNCTION_OUTPUT:
                    messages.add(object("role", "tool", "tool_call_id", string(object, "call_id"),
                            "content", string(object, "output")));
                    break;
                default:
                    break;
            }
        }
        return messages;
    }

    /** The tool calls of the reply being built: the last message if it is the assistant's, else a new one. */
    private static JSONArray lastAssistant(JSONArray messages) {
        JSONObject last = (JSONObject) messages.get(messages.size() - 1);
        if (!"assistant".equals(last.get("role"))) {
            last = object("role", "assistant", "content", null);
            messages.add(last);
        }
        if (!(last.get("tool_calls") instanceof JSONArray)) { last.put("tool_calls", new JSONArray()); }
        return (JSONArray) last.get("tool_calls");
    }

    /** Reads one streamed reply into {@code [tag:llm_canonical_history]} items; package-private for tests. */
    static Response readStream(Reader reader, Consumer<String> delta, Cancellation cancellation, String service) throws Exception {
        TextCollector text = new TextCollector(delta, service);
        OutputBuilder output = new OutputBuilder(service);
        // streamed tool calls by index: id, name, arguments so far
        Map<Integer, String[]> calls = new TreeMap<>();
        Map<Integer, StringBuilder> arguments = new TreeMap<>();
        LlmBackend.readEvents(reader, service, cancellation, (event, data) -> {
            if ("[DONE]".equals(data)) { return true; }
            JSONObject json = parseObject(data);
            if (json.get("error") != null) {
                Object error = json.get("error");
                String message = error instanceof JSONObject ? string((JSONObject) error, "message") : String.valueOf(error);
                throw new IOException(service + " reply failed" + (message.isEmpty() ? "" : ": " + LlmBackend.shorten(message))
                        + "; the partial reply was not saved.");
            }
            if (!(json.get("choices") instanceof JSONArray) || ((JSONArray) json.get("choices")).isEmpty()) { return false; }
            JSONObject choice = (JSONObject) ((JSONArray) json.get("choices")).get(0);
            JSONObject change = choice.get("delta") instanceof JSONObject ? (JSONObject) choice.get("delta") : new JSONObject();
            text.add(string(change, "content"));
            if (change.get("tool_calls") instanceof JSONArray) {
                for (Object item : (JSONArray) change.get("tool_calls")) {
                    if (!(item instanceof JSONObject)) { continue; }
                    JSONObject call = (JSONObject) item;
                    int index = call.get("index") instanceof Number ? ((Number) call.get("index")).intValue() : calls.size();
                    String[] known = calls.computeIfAbsent(index, ignored -> new String[]{"", ""});
                    StringBuilder args = arguments.computeIfAbsent(index, ignored -> new StringBuilder());
                    if (!string(call, "id").isEmpty()) { known[0] = string(call, "id"); }
                    JSONObject function = call.get("function") instanceof JSONObject ? (JSONObject) call.get("function") : new JSONObject();
                    if (!string(function, "name").isEmpty()) { known[1] = string(function, "name"); }
                    Object value = function.get("arguments");
                    // most servers stream the JSON text; some send the arguments as an object
                    args.append(value instanceof JSONObject ? ((JSONObject) value).toJSONString() : value instanceof String ? (String) value : "");
                    if (args.length() > MAX_EVENT || calls.size() > MAX_ITEMS) {
                        throw new IOException(service + " tool call was too large.");
                    }
                }
            }
            String finish = string(choice, "finish_reason");
            if ("length".equals(finish)) {
                throw new IOException(service + " reply reached its length limit; the partial reply was not saved. Ask a narrower question.");
            }
            if ("content_filter".equals(finish)) {
                throw new IOException(service + " stopped the reply (content filter); the partial reply was not saved.");
            }
            return !finish.isEmpty();
        });
        output.flushText(text);
        for (Map.Entry<Integer, String[]> call : calls.entrySet()) {
            String[] known = call.getValue();
            if (known[1].isEmpty()) { throw new IOException(service + " returned a tool call without a name."); }
            String args = arguments.get(call.getKey()).toString();
            output.add(LlmBackend.functionCall(known[0].isEmpty() ? LlmBackend.newCallId("call_") : known[0], known[1],
                    args.isEmpty() ? "{}" : args));
        }
        if (output.items.isEmpty()) {
            throw new IOException(service + " completed without a reply.");
        }
        return new Response(text.all(), output.items);
    }
}
