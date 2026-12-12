package com.rusefi.ui.llm;

import org.junit.jupiter.api.Test;

import javax.swing.*;
import java.awt.Component;
import java.awt.Container;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.FutureTask;

import static org.junit.jupiter.api.Assertions.*;

/** The connection form without its window: which fields each provider shows, and what it accepts. */
class ConnectionDialogTest {
    @Test void fieldsFollowTheProviderAndAnUnchangedNameFollowsToo() throws Exception {
        edt(() -> {
            ConnectionDialog form = new ConnectionDialog(null);
            assertEquals(LlmProvider.ANTHROPIC, provider(form).getSelectedItem());
            assertEquals("Anthropic Claude", field(form, "Name").getText());
            assertTrue(field(form, "API key").isVisible());
            assertFalse(field(form, "Server address").isVisible(), "hosted providers have a fixed address");
            assertNotNull(button(form, "Get an API key..."));

            provider(form).setSelectedItem(LlmProvider.OLLAMA);
            assertEquals("Ollama", field(form, "Name").getText());
            assertFalse(field(form, "API key").isVisible());
            assertEquals("http://localhost:11434", field(form, "Server address").getText());
            assertNotNull(button(form, "Download Ollama..."));

            field(form, "Name").setText("Workshop PC");
            provider(form).setSelectedItem(LlmProvider.OPENAI_COMPATIBLE);
            assertEquals("Workshop PC", field(form, "Name").getText(), "a typed name stays");
            assertEquals("", field(form, "Server address").getText(), "no default address to keep");
            assertTrue(field(form, "Model names").isVisible());
            return null;
        });
    }

    @Test void acceptValidatesBeforeClosing() throws Exception {
        edt(() -> {
            ConnectionDialog form = new ConnectionDialog(null);
            form.accept();
            assertNull(form.result);
            assertEquals("Enter the API key.", error(form));
            field(form, "API key").setText("  sk-ant-test  ");
            form.accept();
            assertEquals(LlmProvider.ANTHROPIC, form.result.provider);
            assertEquals("sk-ant-test", form.result.apiKey);

            ConnectionDialog remote = new ConnectionDialog(null);
            provider(remote).setSelectedItem(LlmProvider.OPENAI_COMPATIBLE);
            field(remote, "Server address").setText("http://192.168.1.5:1234/v1");
            field(remote, "API key").setText("secret-key");
            remote.accept();
            assertNull(remote.result);
            assertTrue(error(remote).contains("https://"));
            return null;
        });
    }

    @Test void editingKeepsTheSavedAddressAndKey() throws Exception {
        ApiConnection saved = ApiConnection.create(LlmProvider.OLLAMA, "Garage", "http://garage:11434", "", 65536, "");
        ApiConnection claude = ApiConnection.create(LlmProvider.ANTHROPIC, "Claude", null, "", 0, "sk-ant-saved");
        edt(() -> {
            ConnectionDialog ollama = new ConnectionDialog(new ChatGptClient.Account("id", saved, false));
            assertFalse(provider(ollama).isEnabled(), "an edit keeps the provider");
            assertEquals("http://garage:11434", field(ollama, "Server address").getText());
            ollama.accept();
            assertEquals(65536, ollama.result.contextLength);
            assertEquals("Garage", ollama.result.name);

            ConnectionDialog key = new ConnectionDialog(new ChatGptClient.Account("id2", claude, false));
            key.accept();
            assertNotNull(key.result, "an empty key keeps the saved one");
            assertEquals("", key.result.apiKey);
            return null;
        });
    }

    @SuppressWarnings("unchecked")
    private static JComboBox<LlmProvider> provider(ConnectionDialog form) {
        return (JComboBox<LlmProvider>) labelled(form, "Provider");
    }

    private static JTextField field(ConnectionDialog form, String label) {
        return (JTextField) labelled(form, label);
    }

    private static Component labelled(ConnectionDialog form, String text) {
        for (JLabel label : all(form.content, JLabel.class)) {
            if (text.equals(label.getText())) { return label.getLabelFor(); }
        }
        throw new AssertionError("No field " + text);
    }

    private static JButton button(ConnectionDialog form, String text) {
        return all(form.content, JButton.class).stream().filter(b -> b.isVisible() && text.equals(b.getText())).findFirst().orElse(null);
    }

    private static String error(ConnectionDialog form) {
        return form.errorForTest();
    }

    private static <T> List<T> all(Component root, Class<T> type) {
        List<T> result = new ArrayList<>();
        collect(root, type, result);
        return result;
    }

    private static <T> void collect(Component component, Class<T> type, List<T> result) {
        if (type.isInstance(component)) { result.add(type.cast(component)); }
        if (component instanceof Container) {
            for (Component child : ((Container) component).getComponents()) { collect(child, type, result); }
        }
    }

    private static <T> T edt(Callable<T> action) throws Exception {
        FutureTask<T> task = new FutureTask<>(action);
        SwingUtilities.invokeAndWait(task);
        return task.get();
    }
}
