package com.rusefi.ui.llm;

import org.json.simple.JSONArray;
import org.json.simple.JSONObject;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static com.rusefi.ui.llm.ChatGptClient.*;
import static com.rusefi.ui.llm.LlmProvider.*;
import static org.junit.jupiter.api.Assertions.*;

/** Provider translation, streaming and API-connection storage, with fake HTTP: no account or network needed. */
@SuppressWarnings("unchecked")
class LlmBackendsTest {
    private static final String PICTURE = "data:image/png;base64,iVBORw0KGgo=";
    private static final String ANTHROPIC_MODELS = "{\"data\":[{\"id\":\"claude-x\",\"display_name\":\"Claude X\",\"type\":\"model\"}],\"has_more\":false}";
    @TempDir Path directory;

    // ---- connection settings -----------------------------------------------------------------------------------

    @Test void connectionSettingsAreValidatedAndNormalized() throws Exception {
        ApiConnection ollama = ApiConnection.create(OLLAMA, "", "localhost:11434/v1/", "", 0, "ignored");
        assertEquals("http://localhost:11434", ollama.baseUrl);
        assertEquals("Ollama", ollama.name);
        assertEquals(ApiConnection.DEFAULT_OLLAMA_CONTEXT, ollama.contextLength);
        assertEquals("", ollama.apiKey, "Ollama takes no key");
        assertEquals("https://api.anthropic.com/v1",
                ApiConnection.create(ANTHROPIC, "Claude", "https://elsewhere.example", "", 0, "sk-ant-key").baseUrl,
                "hosted providers keep their own address");
        assertThrows(IOException.class, () -> ApiConnection.create(OPENAI_COMPATIBLE, "", "http://192.168.1.5:1234/v1", "", 0, "secret-key"),
                "a key never goes over plain HTTP to another computer");
        assertEquals("http://127.0.0.1:1234/v1",
                ApiConnection.create(OPENAI_COMPATIBLE, "", "http://127.0.0.1:1234/v1/", "", 0, "secret-key").baseUrl);
        ApiConnection lan = ApiConnection.create(OPENAI_COMPATIBLE, "LAN", "http://192.168.1.5:1234/v1", "a, b\nc,a", 0, "");
        assertEquals(java.util.Arrays.asList("a", "b", "c"), lan.models);
        assertThrows(IOException.class, () -> ApiConnection.create(ANTHROPIC, "", null, "", 0, "sk-ant\nInjected: header"));
        assertThrows(IOException.class, () -> ApiConnection.create(OPENAI_COMPATIBLE, "", "", "", 0, ""), "needs an address");
        assertThrows(IOException.class, () -> ApiConnection.create(OPENAI_COMPATIBLE, "", "ftp://host/v1", "", 0, ""));
        assertThrows(IOException.class, () -> ApiConnection.create(OPENAI_COMPATIBLE, "", "https://user:pw@host/v1", "", 0, ""));
        assertThrows(IOException.class, () -> ApiConnection.create(OPENAI_COMPATIBLE, "", "https://host/v1", "two words", 0, ""));
        assertThrows(IOException.class, () -> ApiConnection.create(OLLAMA, "", "", "", 1024, ""));
        assertThrows(IOException.class, () -> ApiConnection.create(CHATGPT, "", "", "", 0, ""));

        ApiConnection saved = ApiConnection.fromJson(ApiConnection.create(OPENAI_COMPATIBLE, "Box", "https://box.example/v1",
                "m1", 0, "key-123").toJson());
        assertEquals("Box", saved.name);
        assertEquals("https://box.example/v1", saved.baseUrl);
        assertEquals(Collections.singletonList("m1"), saved.models);
        assertEquals("key-123", saved.apiKey);
        assertFalse(ApiConnection.create(OLLAMA, "", "", "", 0, "").toJson().containsKey("api_key"));

        assertTrue(ApiConnection.isLoopback("[::1]:11434"));
        assertTrue(ApiConnection.isLoopback("localhost"));
        assertTrue(ApiConnection.isLoopback("127.0.0.1:8080"));
        assertFalse(ApiConnection.isLoopback("10.0.0.1:80"));
        assertFalse(ApiConnection.isLoopback("localhost.example.com"));
    }

    @Test void providerErrorsAreShownWithoutTheKey() {
        Map<String, String> headers = new LinkedHashMap<>();
        headers.put("x-api-key", "sk-ant-secret-123456");
        assertEquals("invalid x-api-key ***", ApiHttp.errorMessage(
                "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"invalid x-api-key sk-ant-secret-123456\"}}", headers));
        assertEquals("model 'x' not found", ApiHttp.errorMessage("{\"error\":\"model 'x' not found\"}", headers));
        assertEquals("", ApiHttp.errorMessage("<html>proxy echoing sk-ant-secret-123456</html>", headers));
        ApiHttp.Request request = new ApiHttp.Request("GET", "https://example/models", null, "Example")
                .header("Authorization", "Bearer secret-token-987");
        IOException rejected = ApiHttp.failure(request, 401, "{\"error\":{\"message\":\"Bad key secret-token-987\"}}");
        assertTrue(rejected instanceof AuthRequiredException);
        assertFalse(rejected.getMessage().contains("secret-token-987"));
        assertTrue(rejected.getMessage().contains("HTTP 401"));
        assertTrue(ApiHttp.failure(request, 400, "{\"error\":{\"status\":\"INVALID_ARGUMENT\",\"details\":[{\"reason\":\"API_KEY_INVALID\"}]}}")
                instanceof AuthRequiredException, "Gemini reports a bad key as HTTP 400");
        assertFalse(ApiHttp.failure(request, 500, "") instanceof AuthRequiredException);
    }

    // ---- Anthropic ---------------------------------------------------------------------------------------------

    @Test void anthropicRequestMergesTurnsAndCachesTheStablePrefix() throws Exception {
        JSONArray history = conversation();
        JSONObject body = AnthropicBackend.requestBody(history, tools(), "Be careful.", "claude-x");
        assertEquals("claude-x", body.get("model"));
        assertEquals(true, body.get("stream"));
        JSONObject system = (JSONObject) ((JSONArray) body.get("system")).get(0);
        assertEquals("Be careful.", system.get("text"));
        assertNotNull(system.get("cache_control"));
        JSONArray definitions = (JSONArray) body.get("tools");
        assertEquals("read_live_values", ((JSONObject) definitions.get(0)).get("name"));
        assertNotNull(((JSONObject) definitions.get(0)).get("input_schema"));
        assertNotNull(((JSONObject) definitions.get(definitions.size() - 1)).get("cache_control"));

        JSONArray messages = (JSONArray) body.get("messages");
        assertEquals(3, messages.size(), "user / assistant text+tool_use / user tool_result+next prompt, reasoning dropped");
        JSONArray first = content(messages, 0);
        assertEquals("text", type(first, 0));
        assertEquals("image", type(first, 1));
        assertEquals("image/png", ((JSONObject) ((JSONObject) first.get(1)).get("source")).get("media_type"));
        JSONArray reply = content(messages, 1);
        assertEquals("assistant", ((JSONObject) messages.get(1)).get("role"));
        assertEquals("text", type(reply, 0));
        assertEquals("tool_use", type(reply, 1));
        assertEquals("call_1", ((JSONObject) reply.get(1)).get("id"));
        assertEquals(object("names", array("VBatt")), ((JSONObject) reply.get(1)).get("input"));
        JSONArray result = content(messages, 2);
        assertEquals("tool_result", type(result, 0));
        assertEquals("call_1", ((JSONObject) result.get(0)).get("tool_use_id"));
        assertEquals("text", type(result, 1), "the next prompt joins the tool result's user message");
        JSONArray last = content(messages, 2);
        assertEquals("And now?", ((JSONObject) last.get(1)).get("text"));
        assertNotNull(((JSONObject) last.get(last.size() - 1)).get("cache_control"));
    }

    @Test void anthropicStreamBecomesCanonicalItems() throws Exception {
        StringBuilder visible = new StringBuilder();
        String stream = sse("message_start", object("type", "message_start", "message", object("id", "msg_1")))
                + sse("content_block_start", object("type", "content_block_start", "index", 0, "content_block", object("type", "text", "text", "")))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 0, "delta", object("type", "text_delta", "text", "Checking ")))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 0, "delta", object("type", "text_delta", "text", "λ")))
                + sse("content_block_stop", object("type", "content_block_stop", "index", 0))
                + sse("ping", object("type", "ping"))
                + sse("content_block_start", object("type", "content_block_start", "index", 1, "content_block",
                        object("type", "tool_use", "id", "toolu_1", "name", "read_live_values", "input", new JSONObject())))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 1, "delta",
                        object("type", "input_json_delta", "partial_json", "{\"names\": [\"RPM")))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 1, "delta",
                        object("type", "input_json_delta", "partial_json", "Value\"]}")))
                + sse("content_block_stop", object("type", "content_block_stop", "index", 1))
                + sse("message_delta", object("type", "message_delta", "delta", object("stop_reason", "tool_use")))
                + sse("message_stop", object("type", "message_stop"));
        Response response = AnthropicBackend.readStream(new StringReader(stream), visible::append, new Cancellation());
        assertEquals("Checking λ", visible.toString());
        assertEquals(2, response.output.size());
        assertEquals("Checking λ", LlmBackend.text((JSONObject) response.output.get(0)));
        JSONObject call = (JSONObject) response.output.get(1);
        assertEquals(LlmBackend.Kind.FUNCTION_CALL, LlmBackend.kind(call));
        assertEquals("toolu_1", call.get("call_id"));
        assertEquals(object("names", array("RPMValue")), parseObject((String) call.get("arguments")));

        String truncated = sse("content_block_start", object("type", "content_block_start", "index", 0, "content_block", object("type", "text", "text", "")))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 0, "delta", object("type", "text_delta", "text", "Partial")));
        assertThrows(IOException.class, () -> AnthropicBackend.readStream(new StringReader(truncated), ignored -> { }, new Cancellation()));
        String tooLong = truncated + sse("message_delta", object("type", "message_delta", "delta", object("stop_reason", "max_tokens")))
                + sse("message_stop", object("type", "message_stop"));
        assertThrows(IOException.class, () -> AnthropicBackend.readStream(new StringReader(tooLong), ignored -> { }, new Cancellation()));
        IOException overloaded = assertThrows(IOException.class, () -> AnthropicBackend.readStream(new StringReader(
                sse("error", object("type", "error", "error", object("type", "overloaded_error", "message", "Overloaded")))),
                ignored -> { }, new Cancellation()));
        assertTrue(overloaded.getMessage().contains("Overloaded"));
    }

    @Test void anthropicToolRoundTripThroughTheAgent() throws Exception {
        FakeApiHttp http = new FakeApiHttp();
        http.replies.add(sse("content_block_start", object("type", "content_block_start", "index", 0, "content_block",
                        object("type", "tool_use", "id", "toolu_9", "name", "ecu_info", "input", new JSONObject())))
                + sse("content_block_stop", object("type", "content_block_stop", "index", 0))
                + sse("message_stop", object("type", "message_stop")));
        http.replies.add(sse("content_block_start", object("type", "content_block_start", "index", 0, "content_block", object("type", "text", "text", "")))
                + sse("content_block_delta", object("type", "content_block_delta", "index", 0, "delta", object("type", "text_delta", "text", "Firmware OK")))
                + sse("message_stop", object("type", "message_stop")));
        LlmBackend backend = LlmBackend.create(ApiConnection.create(ANTHROPIC, "", null, "", 0, "sk-ant-test"), http);
        AtomicInteger executed = new AtomicInteger();
        ChatGptAgent.Tools tools = new ChatGptAgent.Tools() {
            @Override public JSONArray definitions() { return array(tool("ecu_info", new JSONObject())); }
            @Override public void checkConnected() { }
            @Override public JSONObject execute(String name, JSONObject arguments, Runnable cancellation) {
                executed.incrementAndGet();
                return object("signature", "rusEFI-test");
            }
        };
        StringBuilder visible = new StringBuilder();
        JSONArray history = ChatGptAgent.run((input, definitions, delta, c) -> backend.respond("claude-x", input, definitions,
                ChatGptAgent.INSTRUCTIONS, delta, c), tools, new JSONArray(), "Identify the ECU", visible::append, ignored -> { },
                new Cancellation());
        assertEquals(1, executed.get());
        assertEquals("Firmware OK", visible.toString());
        assertEquals(LlmBackend.Kind.USER, LlmBackend.kind(history.get(0)));
        assertEquals(LlmBackend.Kind.FUNCTION_CALL, LlmBackend.kind(history.get(1)));
        assertEquals(LlmBackend.Kind.FUNCTION_OUTPUT, LlmBackend.kind(history.get(2)));
        assertEquals(LlmBackend.Kind.ASSISTANT, LlmBackend.kind(history.get(3)));
        ApiHttp.Request second = http.last();
        assertEquals("https://api.anthropic.com/v1/messages", second.url);
        assertEquals("sk-ant-test", second.headers.get("x-api-key"));
        assertEquals(AnthropicBackend.VERSION, second.headers.get("anthropic-version"));
        JSONArray messages = (JSONArray) parseObject(second.body).get("messages");
        JSONObject result = (JSONObject) content(messages, 2).get(0);
        assertEquals("toolu_9", result.get("tool_use_id"));
        assertTrue(((String) result.get("content")).contains("rusEFI-test"));
    }

    // ---- Gemini ------------------------------------------------------------------------------------------------

    @Test void geminiSchemasKeepOnlyWhatGeminiAccepts() throws Exception {
        JSONObject names = object("type", "array", "minItems", 1, "maxItems", 32, "uniqueItems", true,
                "items", object("type", "string", "maxLength", 256));
        JSONObject parameters = object("type", "object", "properties", object("names", names,
                "mode", object("type", array("string", "null"), "enum", array("literal", "keywords"))),
                "required", array("names"), "additionalProperties", false);
        JSONObject body = GeminiBackend.requestBody(new JSONArray(), array(tool("read_live_values", parameters),
                tool("ecu_info", object("type", "object", "properties", new JSONObject(), "required", new JSONArray(),
                        "additionalProperties", false))), "Be careful.");
        JSONArray declarations = (JSONArray) ((JSONObject) ((JSONArray) body.get("tools")).get(0)).get("functionDeclarations");
        JSONObject read = (JSONObject) ((JSONObject) declarations.get(0)).get("parameters");
        assertFalse(read.containsKey("additionalProperties"));
        JSONObject cleanNames = (JSONObject) ((JSONObject) read.get("properties")).get("names");
        assertFalse(cleanNames.containsKey("uniqueItems"));
        assertEquals(256, ((JSONObject) cleanNames.get("items")).get("maxLength"));
        JSONObject mode = (JSONObject) ((JSONObject) read.get("properties")).get("mode");
        assertEquals("string", mode.get("type"));
        assertEquals(true, mode.get("nullable"));
        assertFalse(((JSONObject) declarations.get(1)).containsKey("parameters"), "no parameters rather than an empty object");
        assertEquals("Be careful.", ((JSONObject) ((JSONArray) ((JSONObject) body.get("systemInstruction")).get("parts")).get(0)).get("text"));
        assertFalse(GeminiBackend.schema(object("type", "integer", "enum", array(1, 2))).containsKey("enum"));
    }

    @Test void geminiReplaysThoughtSignaturesAndCallIds() throws Exception {
        String stream = "data: " + object("candidates", array(object("content", object("role", "model",
                "parts", array(object("text", "Looking"), object("thought", true, "text", "hidden reasoning")))))) + "\n\n"
                + "data: " + object("candidates", array(object("content", object("role", "model", "parts", array(
                        object("functionCall", object("name", "ecu_info", "args", new JSONObject()), "thoughtSignature", "sig-1"),
                        object("functionCall", object("id", "fc-2", "name", "read_live_values", "args", object("names", array("VBatt")))))),
                "finishReason", "STOP"))) + "\n\n";
        StringBuilder visible = new StringBuilder();
        Response response = GeminiBackend.readStream(new StringReader(stream), visible::append, new Cancellation());
        assertEquals("Looking", visible.toString(), "thought summaries are not shown");
        assertEquals(3, response.output.size());
        JSONObject first = (JSONObject) response.output.get(1);
        assertTrue(((String) first.get("call_id")).startsWith("gemini_"));
        assertEquals("sig-1", first.get(GeminiBackend.SIGNATURE));
        assertNull(first.get(GeminiBackend.HAS_ID));
        JSONObject second = (JSONObject) response.output.get(2);
        assertEquals("fc-2", second.get("call_id"));
        assertEquals(true, second.get(GeminiBackend.HAS_ID));

        JSONArray history = array(object("role", "user", "content", array(object("type", "input_text", "text", "Help"),
                object("type", "input_image", "image_url", PICTURE))));
        history.addAll(response.output);
        history.add(object("type", "function_call_output", "call_id", first.get("call_id"), "output", "{\"signature\":\"x\"}"));
        history.add(object("type", "function_call_output", "call_id", "fc-2", "output", "not json"));
        JSONArray contents = GeminiBackend.contents(history);
        assertEquals(3, contents.size());
        JSONArray user = parts(contents, 0);
        assertEquals("image/png", ((JSONObject) ((JSONObject) user.get(1)).get("inlineData")).get("mimeType"));
        JSONArray model = parts(contents, 1);
        assertEquals("model", ((JSONObject) contents.get(1)).get("role"));
        assertEquals("Looking", ((JSONObject) model.get(0)).get("text"));
        assertEquals("sig-1", ((JSONObject) model.get(1)).get("thoughtSignature"));
        assertFalse(((JSONObject) ((JSONObject) model.get(1)).get("functionCall")).containsKey("id"));
        assertEquals("fc-2", ((JSONObject) ((JSONObject) model.get(2)).get("functionCall")).get("id"));
        JSONArray results = parts(contents, 2);
        JSONObject firstResult = (JSONObject) ((JSONObject) results.get(0)).get("functionResponse");
        assertEquals("ecu_info", firstResult.get("name"));
        assertEquals(object("signature", "x"), firstResult.get("response"));
        JSONObject secondResult = (JSONObject) ((JSONObject) results.get(1)).get("functionResponse");
        assertEquals("fc-2", secondResult.get("id"));
        assertEquals(object("output", "not json"), secondResult.get("response"));

        String blocked = "data: " + object("candidates", array(object("content", object("parts", array(object("text", "Par"))),
                "finishReason", "SAFETY"))) + "\n\n";
        assertThrows(IOException.class, () -> GeminiBackend.readStream(new StringReader(blocked), ignored -> { }, new Cancellation()));
        assertThrows(IOException.class, () -> GeminiBackend.readStream(new StringReader("data: "
                + object("candidates", array(object("content", object("parts", array(object("text", "Par")))))) + "\n\n"),
                ignored -> { }, new Cancellation()), "a stream without finishReason is partial");
    }

    @Test void geminiListsOnlyChatModelsAndKeepsTheKeyOutOfUrls() throws Exception {
        FakeApiHttp http = new FakeApiHttp();
        http.replies.add(object("models", array(
                object("name", "models/gemini-2.5-flash", "displayName", "Gemini 2.5 Flash", "supportedGenerationMethods", array("generateContent")),
                object("name", "models/gemini-embedding-001", "supportedGenerationMethods", array("embedContent")),
                object("name", "models/gemini-3-pro-preview", "displayName", "Gemini 3 Pro", "supportedGenerationMethods", array("generateContent")),
                object("name", "models/imagen-4", "supportedGenerationMethods", array("predict")))).toJSONString());
        LlmBackend backend = LlmBackend.create(ApiConnection.create(GEMINI, "", null, "", 0, "AIza-test-key"), http);
        java.util.List<Model> models = backend.models(new Cancellation());
        assertEquals(2, models.size());
        assertEquals("gemini-3-pro-preview", models.get(0).slug);
        assertFalse(http.last().url.contains("AIza-test-key"));
        assertEquals("AIza-test-key", http.last().headers.get("x-goog-api-key"));
        assertThrows(IOException.class, () -> backend.respond("../files", new JSONArray(), new JSONArray(), "", ignored -> { },
                new Cancellation()));
    }

    // ---- OpenAI-compatible and Ollama -------------------------------------------------------------------------

    @Test void chatCompletionsAssemblesStreamedToolCalls() throws Exception {
        String stream = "data: " + object("choices", array(object("delta", object("role", "assistant", "content", "Hi")))) + "\n\n"
                + "data: " + object("choices", array(object("delta", object("tool_calls", array(object("index", 0, "id", "call_a",
                        "type", "function", "function", object("name", "read_live_values", "arguments", "{\"names\":"))))))) + "\n\n"
                + "data: " + object("choices", array(object("delta", object("tool_calls", array(object("index", 0,
                        "function", object("arguments", "[\"VBatt\"]}"))))))) + "\n\n"
                + "data: " + object("choices", array(object("delta", new JSONObject(), "finish_reason", "tool_calls"))) + "\n\n"
                + "data: [DONE]\n\n";
        Response response = ChatCompletionsBackend.readStream(new StringReader(stream), ignored -> { }, new Cancellation(), "box");
        assertEquals(2, response.output.size());
        JSONObject call = (JSONObject) response.output.get(1);
        assertEquals("call_a", call.get("call_id"));
        assertEquals(object("names", array("VBatt")), parseObject((String) call.get("arguments")));

        JSONArray history = conversation();
        JSONArray messages = ChatCompletionsBackend.messages(history, "Be careful.");
        assertEquals("system", ((JSONObject) messages.get(0)).get("role"));
        JSONArray userParts = (JSONArray) ((JSONObject) messages.get(1)).get("content");
        assertEquals("image_url", type(userParts, 1));
        JSONObject assistant = (JSONObject) messages.get(2);
        assertEquals("Let me read the battery voltage.", assistant.get("content"));
        assertEquals("call_1", ((JSONObject) ((JSONArray) assistant.get("tool_calls")).get(0)).get("id"));
        assertEquals("tool", ((JSONObject) messages.get(3)).get("role"));
        assertEquals("call_1", ((JSONObject) messages.get(3)).get("tool_call_id"));

        assertThrows(IOException.class, () -> ChatCompletionsBackend.readStream(new StringReader("data: "
                + object("choices", array(object("delta", object("content", "Par")))) + "\n\n"), ignored -> { }, new Cancellation(), "box"));
        assertThrows(IOException.class, () -> ChatCompletionsBackend.readStream(new StringReader("data: "
                + object("choices", array(object("delta", object("content", "Par"), "finish_reason", "length"))) + "\n\n"),
                ignored -> { }, new Cancellation(), "box"));
    }

    @Test void compatibleServerOffersTypedModelsWhenItCannotListThem() throws Exception {
        FakeApiHttp http = new FakeApiHttp();
        http.replies.add(new IOException("box request failed (HTTP 404)."));
        LlmBackend backend = LlmBackend.create(ApiConnection.create(OPENAI_COMPATIBLE, "", "https://box.example/v1", "my-model", 0, "k-123"), http);
        assertEquals("my-model", backend.models(new Cancellation()).get(0).slug);
        assertEquals("Bearer k-123", http.last().headers.get("Authorization"));
        http.replies.add(new AuthRequiredException("rejected"));
        assertThrows(AuthRequiredException.class, () -> backend.models(new Cancellation()), "a rejected key is not hidden");
    }

    @Test void ollamaUsesItsNativeApiWithTheContextWindow() throws Exception {
        JSONObject body = OllamaBackend.requestBody("qwen3", conversation(), tools(), "Be careful.", 16384);
        assertEquals(16384, ((JSONObject) body.get("options")).get("num_ctx"));
        JSONArray messages = (JSONArray) body.get("messages");
        assertEquals(array("iVBORw0KGgo="), ((JSONObject) messages.get(1)).get("images"));
        JSONObject assistant = (JSONObject) messages.get(2);
        JSONObject call = (JSONObject) ((JSONObject) ((JSONArray) assistant.get("tool_calls")).get(0)).get("function");
        assertEquals(object("names", array("VBatt")), call.get("arguments"), "Ollama takes arguments as an object");
        assertEquals("read_live_values", ((JSONObject) messages.get(3)).get("tool_name"));

        String stream = object("message", object("role", "assistant", "content", "Let me check")) + "\n"
                + object("message", object("role", "assistant", "content", "", "tool_calls", array(object("function",
                        object("name", "ecu_info", "arguments", new JSONObject()))))) + "\n"
                + object("message", object("role", "assistant", "content", ""), "done", true, "done_reason", "stop") + "\n";
        Response response = OllamaBackend.readStream(new StringReader(stream), ignored -> { }, new Cancellation());
        assertEquals(2, response.output.size());
        assertTrue(((String) ((JSONObject) response.output.get(1)).get("call_id")).startsWith("ollama_"));
        assertThrows(IOException.class, () -> OllamaBackend.readStream(new StringReader(
                object("message", object("content", "Par"), "done", true, "done_reason", "length") + "\n"), ignored -> { }, new Cancellation()));
        IOException noTools = assertThrows(IOException.class, () -> OllamaBackend.readStream(new StringReader(
                "{\"error\":\"gemma3 does not support tools\"}\n"), ignored -> { }, new Cancellation()));
        assertTrue(noTools.getMessage().contains("does not support tools"));

        FakeApiHttp http = new FakeApiHttp();
        http.replies.add("{\"models\":[{\"name\":\"qwen3:8b\"},{\"name\":\"nomic-embed-text:latest\"}]}");
        LlmBackend backend = LlmBackend.create(ApiConnection.create(OLLAMA, "", "", "", 0, ""), http);
        assertEquals(1, backend.models(new Cancellation()).size());
        assertEquals("http://localhost:11434/api/tags", http.last().url);
        assertTrue(http.last().headers.isEmpty(), "no credentials go to Ollama");
    }

    @Test void openAiApiKeySendsHistoryAsIsWithoutUnusableReasoning() throws Exception {
        JSONArray history = array(object("role", "user", "content", "Hi"),
                object("type", "reasoning", "id", "rs_1", "summary", new JSONArray()),
                object("type", "reasoning", "id", "rs_2", "encrypted_content", "opaque"));
        JSONObject body = OpenAiResponsesBackend.requestBody("gpt-x", history, tools(), "Be careful.");
        JSONArray input = (JSONArray) body.get("input");
        assertEquals(2, input.size());
        assertEquals("rs_2", ((JSONObject) input.get(1)).get("id"));
        assertEquals(false, body.get("store"));
        assertTrue(OpenAiResponsesBackend.isChatModel("gpt-5.1"));
        assertTrue(OpenAiResponsesBackend.isChatModel("o4-mini"));
        assertFalse(OpenAiResponsesBackend.isChatModel("gpt-4o-mini-tts"));
        assertFalse(OpenAiResponsesBackend.isChatModel("text-embedding-3-large"));
        assertFalse(OpenAiResponsesBackend.isChatModel("omni-moderation-latest"));
    }

    // ---- saved connections ------------------------------------------------------------------------------------

    @Test void apiConnectionsAreCheckedSavedUsedAndForgotten() throws Exception {
        FakeApiHttp http = new FakeApiHttp();
        Cancellation cancellation = new Cancellation();
        ApiConnection claude = ApiConnection.create(ANTHROPIC, "Claude", null, "", 0, "sk-ant-test-key");
        String id;
        try (ChatGptClient client = new ChatGptClient(directory, noChatGpt(), http)) {
            http.replies.add(new AuthRequiredException("Anthropic request failed (HTTP 401)."));
            assertThrows(IOException.class, () -> client.saveApiConnection(null, claude, cancellation));
            assertTrue(client.accounts().isEmpty(), "a rejected key is not saved");

            http.replies.add(ANTHROPIC_MODELS);
            id = client.saveApiConnection(null, claude, cancellation);
            assertEquals("https://api.anthropic.com/v1/models?limit=1000", http.last().url);
            Account account = client.accounts().get(0);
            assertEquals(ANTHROPIC, account.provider);
            assertTrue(account.connected && account.planEnabled && !account.reLoginRequired);
            assertEquals("Anthropic", account.recipient());
            assertEquals("", account.settings.apiKey, "the UI never holds the key");

            http.replies.add(ANTHROPIC_MODELS);
            assertEquals("claude-x", client.models(id, cancellation).get(0).slug);
            http.replies.add(sse("content_block_start", object("type", "content_block_start", "index", 0, "content_block", object("type", "text", "text", "Hello")))
                    + sse("message_stop", object("type", "message_stop")));
            Response reply = client.respondWithTools(id, "claude-x", array(object("role", "user", "content", "Hi")), tools(),
                    ignored -> { }, cancellation);
            assertEquals("Hello", reply.text);
            JSONObject sent = parseObject(http.last().body);
            assertEquals("claude-x", sent.get("model"));
            assertEquals(ChatGptAgent.INSTRUCTIONS, ((JSONObject) ((JSONArray) sent.get("system")).get(0)).get("text"));

            http.replies.add(ANTHROPIC_MODELS);
            client.saveApiConnection(id, ApiConnection.create(ANTHROPIC, "Work", null, "", 0, ""), cancellation);
            assertEquals("sk-ant-test-key", http.last().headers.get("x-api-key"), "an empty key keeps the saved one");
            assertEquals("Work - Anthropic Claude", client.accounts().get(0).label);

            http.replies.add(new AuthRequiredException("Anthropic request failed (HTTP 401)."));
            assertThrows(AuthRequiredException.class, () -> client.models(id, cancellation));
            assertTrue(client.accounts().get(0).reLoginRequired, "a rejected key asks for a new one");

            assertTrue(client.signOut(id, cancellation));
            assertFalse(client.accounts().get(0).connected);
            int requests = http.requests.size();
            assertThrows(AuthRequiredException.class, () -> client.models(id, cancellation));
            assertEquals(requests, http.requests.size(), "no request without a key");
            client.rememberLastAccount(id);
        }
        String saved = new String(Files.readAllBytes(directory.resolve("accounts.json")), StandardCharsets.UTF_8);
        assertFalse(saved.contains("sk-ant-test-key"), "sign-out removes the key from disk");
        try (ChatGptClient reopened = new ChatGptClient(directory, noChatGpt(), http)) {
            assertEquals(1, reopened.accounts().size());
            reopened.removeApiConnection(id);
            assertTrue(reopened.accounts().isEmpty());
            assertEquals("", reopened.lastAccount());
        }
    }

    @Test void connectionsFromNewerVersionsAreKeptButNotOffered() throws Exception {
        try (ChatGptStore store = new ChatGptStore(directory)) {
            store.data.put(ChatGptClient.API_CONNECTIONS, object("future-id", object("provider", "future", "label", "Future"),
                    "broken-id", "not an object"));
            ((JSONObject) store.data.get("profiles")).put("chatgpt-id", object("client_id", "client", "label", "Connection 1",
                    "email", "a@example.com"));
            store.save();
        }
        try (ChatGptClient client = new ChatGptClient(directory, noChatGpt(), new FakeApiHttp())) {
            assertEquals(1, client.accounts().size());
            assertEquals(CHATGPT, client.accounts().get(0).provider);
            client.rememberLastAccount("chatgpt-id");
        }
        String saved = new String(Files.readAllBytes(directory.resolve("accounts.json")), StandardCharsets.UTF_8);
        assertTrue(saved.contains("future-id"));
    }

    // ---- helpers ----------------------------------------------------------------------------------------------

    /** A user message with a picture, a reply with text and a tool call, its result, and the next prompt. */
    private static JSONArray conversation() {
        return array(
                object("role", "user", "content", array(object("type", "input_text", "text", "Engine stalls"),
                        object("type", "input_image", "image_url", PICTURE))),
                LlmBackend.assistantMessage("Let me read the battery voltage."),
                LlmBackend.functionCall("call_1", "read_live_values", "{\"names\":[\"VBatt\"]}"),
                object("type", "function_call_output", "call_id", "call_1", "output", "{\"values\":[]}"),
                object("type", "reasoning", "id", "rs_ignored"),
                object("role", "user", "content", "And now?"));
    }

    private static JSONArray tools() {
        return array(tool("read_live_values", object("type", "object", "properties", object("names", object("type", "array")),
                "required", array("names"), "additionalProperties", false)));
    }

    private static JSONObject tool(String name, JSONObject parameters) {
        return object("type", "function", "name", name, "description", "Reads " + name, "strict", false, "parameters", parameters);
    }

    private static ChatGptClient.Transport noChatGpt() {
        return (method, url, token, contentType, body, cancellation) -> { throw new AssertionError("ChatGPT is not used"); };
    }

    private static String sse(String event, JSONObject data) {
        return "event: " + event + "\ndata: " + data.toJSONString() + "\n\n";
    }

    private static JSONArray content(JSONArray messages, int index) {
        return (JSONArray) ((JSONObject) messages.get(index)).get("content");
    }

    private static JSONArray parts(JSONArray contents, int index) {
        return (JSONArray) ((JSONObject) contents.get(index)).get("parts");
    }

    private static String type(JSONArray content, int index) {
        return (String) ((JSONObject) content.get(index)).get("type");
    }

    private static JSONArray array(Object... values) {
        JSONArray result = new JSONArray();
        Collections.addAll(result, values);
        return result;
    }
}
