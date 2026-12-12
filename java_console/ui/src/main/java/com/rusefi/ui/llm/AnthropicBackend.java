package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;

import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;

import static com.rusefi.ui.llm.ChatGptClient.*;

/** Anthropic Messages API with an API key: streamed replies and client tools. */
@SuppressWarnings("unchecked") // json-simple exposes raw collections.
final class AnthropicBackend implements LlmBackend {
    static final String SERVICE = "Anthropic";
    static final String VERSION = "2023-06-01";
    static final int MAX_TOKENS = 8192;
    private final ApiConnection connection;
    private final ApiHttp.Http http;

    AnthropicBackend(ApiConnection connection, ApiHttp.Http http) {
        this.connection = connection;
        this.http = http;
    }

    private ApiHttp.Request request(String method, String path, String body) {
        return new ApiHttp.Request(method, connection.baseUrl + path, body, SERVICE)
                .header("x-api-key", connection.apiKey)
                .header("anthropic-version", VERSION);
    }

    @Override public List<Model> models(Cancellation cancellation) throws Exception {
        JSONObject result = ApiHttp.json(http, request("GET", "/models?limit=1000", null), cancellation);
        List<Model> models = new ArrayList<>();
        if (!(result.get("data") instanceof JSONArray)) {
            throw new IOException(SERVICE + " returned an unsupported model list.");
        }
        // newest first, as the API lists them
        for (Object item : (JSONArray) result.get("data")) {
            if (!(item instanceof JSONObject)) { continue; }
            String id = string((JSONObject) item, "id");
            String name = string((JSONObject) item, "display_name");
            if (!id.isEmpty()) { models.add(new Model(id, name.isEmpty() ? id : name)); }
        }
        return models;
    }

    @Override public Response respond(String model, JSONArray history, JSONArray tools, String instructions,
                                      Consumer<String> delta, Cancellation cancellation) throws Exception {
        JSONObject body = requestBody(history, tools, instructions, model);
        try (Reader reader = http.request(request("POST", "/messages", body.toJSONString())
                .header("Accept", "text/event-stream"), cancellation)) {
            return readStream(reader, delta, cancellation);
        }
    }

    /** The request for {@code model}; package-private for tests. */
    static JSONObject requestBody(JSONArray history, JSONArray tools, String instructions, String model) throws IOException {
        JSONArray definitions = new JSONArray();
        for (Object item : tools) {
            JSONObject tool = (JSONObject) item;
            definitions.add(object("name", LlmBackend.toolName(tool), "description", string(tool, "description"),
                    "input_schema", LlmBackend.toolParameters(tool)));
        }
        // the tools and instructions are the same on every request of a conversation: cache them
        if (!definitions.isEmpty()) {
            ((JSONObject) definitions.get(definitions.size() - 1)).put("cache_control", object("type", "ephemeral"));
        }
        JSONArray system = new JSONArray();
        system.add(object("type", "text", "text", instructions, "cache_control", object("type", "ephemeral")));
        JSONArray messages = messages(history);
        // and the conversation so far, which the next tool round sends again
        if (!messages.isEmpty()) {
            JSONArray content = (JSONArray) ((JSONObject) messages.get(messages.size() - 1)).get("content");
            ((JSONObject) content.get(content.size() - 1)).put("cache_control", object("type", "ephemeral"));
        }
        JSONObject body = object("max_tokens", MAX_TOKENS, "system", system, "messages", messages, "stream", true);
        if (model != null) { body.put("model", model); }
        if (!definitions.isEmpty()) { body.put("tools", definitions); }
        return body;
    }

    /** {@code [tag:llm_canonical_history]} items as Anthropic messages, same-role neighbours merged. */
    static JSONArray messages(JSONArray history) throws IOException {
        JSONArray messages = new JSONArray();
        for (Object item : history) {
            JSONObject object = item instanceof JSONObject ? (JSONObject) item : null;
            switch (LlmBackend.kind(item)) {
                case USER: {
                    JSONArray content = new JSONArray();
                    String text = LlmBackend.text(object);
                    if (!text.isEmpty()) { content.add(object("type", "text", "text", text)); }
                    for (Object url : LlmBackend.images(object)) {
                        String[] image = LlmBackend.dataUrl((String) url);
                        content.add(object("type", "image", "source",
                                object("type", "base64", "media_type", image[0], "data", image[1])));
                    }
                    append(messages, "user", content);
                    break;
                }
                case ASSISTANT: {
                    String text = LlmBackend.text(object);
                    if (!text.isEmpty()) {
                        JSONArray content = new JSONArray();
                        content.add(object("type", "text", "text", text));
                        append(messages, "assistant", content);
                    }
                    break;
                }
                case FUNCTION_CALL: {
                    JSONArray content = new JSONArray();
                    content.add(object("type", "tool_use", "id", string(object, "call_id"), "name", string(object, "name"),
                            "input", LlmBackend.argumentsObject(object)));
                    append(messages, "assistant", content);
                    break;
                }
                case FUNCTION_OUTPUT: {
                    JSONArray content = new JSONArray();
                    content.add(object("type", "tool_result", "tool_use_id", string(object, "call_id"),
                            "content", string(object, "output")));
                    append(messages, "user", content);
                    break;
                }
                default:
                    break;
            }
        }
        return messages;
    }

    private static void append(JSONArray messages, String role, JSONArray content) {
        if (content.isEmpty()) { return; }
        JSONObject last = messages.isEmpty() ? null : (JSONObject) messages.get(messages.size() - 1);
        if (last != null && role.equals(last.get("role"))) {
            ((JSONArray) last.get("content")).addAll(content);
        } else {
            messages.add(object("role", role, "content", content));
        }
    }

    /** Reads one streamed reply into {@code [tag:llm_canonical_history]} items; package-private for tests. */
    static Response readStream(Reader reader, Consumer<String> delta, Cancellation cancellation) throws Exception {
        TextCollector text = new TextCollector(delta, SERVICE);
        OutputBuilder output = new OutputBuilder(SERVICE);
        // the tool_use block being streamed: id, name and its argument JSON so far
        String[] tool = new String[2];
        StringBuilder arguments = new StringBuilder();
        String[] stopReason = {""};
        LlmBackend.readEvents(reader, SERVICE, cancellation, (event, data) -> {
            JSONObject json = parseObject(data);
            String type = string(json, "type");
            if ("content_block_start".equals(type)) {
                JSONObject block = json.get("content_block") instanceof JSONObject ? (JSONObject) json.get("content_block") : new JSONObject();
                if ("tool_use".equals(string(block, "type"))) {
                    output.flushText(text);
                    tool[0] = string(block, "id");
                    tool[1] = string(block, "name");
                    arguments.setLength(0);
                } else if ("text".equals(string(block, "type"))) {
                    text.add(string(block, "text"));
                }
            } else if ("content_block_delta".equals(type)) {
                JSONObject change = json.get("delta") instanceof JSONObject ? (JSONObject) json.get("delta") : new JSONObject();
                if ("text_delta".equals(string(change, "type"))) {
                    text.add(string(change, "text"));
                } else if ("input_json_delta".equals(string(change, "type")) && tool[0] != null) {
                    arguments.append(string(change, "partial_json"));
                    if (arguments.length() > MAX_EVENT) { throw new IOException(SERVICE + " tool call was too large."); }
                }
            } else if ("content_block_stop".equals(type)) {
                if (tool[0] != null) {
                    if (tool[0].isEmpty()) { throw new IOException(SERVICE + " returned a tool call without an ID."); }
                    output.add(LlmBackend.functionCall(tool[0], tool[1], arguments.length() == 0 ? "{}" : arguments.toString()));
                    tool[0] = null;
                }
            } else if ("message_delta".equals(type)) {
                JSONObject change = json.get("delta") instanceof JSONObject ? (JSONObject) json.get("delta") : new JSONObject();
                if (!string(change, "stop_reason").isEmpty()) { stopReason[0] = string(change, "stop_reason"); }
            } else if ("message_stop".equals(type)) {
                return true;
            } else if ("error".equals(type)) {
                JSONObject error = json.get("error") instanceof JSONObject ? (JSONObject) json.get("error") : new JSONObject();
                String message = string(error, "message");
                throw new IOException(SERVICE + " reply failed" + (message.isEmpty() ? "" : ": " + LlmBackend.shorten(message))
                        + "; the partial reply was not saved.");
            }
            return false;
        });
        if ("max_tokens".equals(stopReason[0])) {
            throw new IOException(SERVICE + " reply reached its length limit; the partial reply was not saved. Ask a narrower question.");
        }
        output.flushText(text);
        if (output.items.isEmpty()) {
            throw new IOException(SERVICE + " completed without a reply.");
        }
        return new Response(text.all(), output.items);
    }
}
