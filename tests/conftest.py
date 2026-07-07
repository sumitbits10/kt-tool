"""Shared pytest fixtures for kt-tool tests."""

import os
import shutil

import pytest

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def tmp_fixtures_dir(tmp_path):
    """Create a temp directory populated with copies of the sample fixture files."""
    dest = tmp_path / "fixtures"
    shutil.copytree(FIXTURES_DIR, dest)
    return dest


@pytest.fixture
def sample_java_content():
    """Return sample Java source code as a string."""
    return (
        'package com.example.service;\n'
        '\n'
        'import java.util.List;\n'
        'import java.util.Optional;\n'
        '\n'
        '/**\n'
        ' * Sample service for managing users.\n'
        ' */\n'
        'public class UserService {\n'
        '\n'
        '    private final UserRepository repository;\n'
        '\n'
        '    public UserService(UserRepository repository) {\n'
        '        this.repository = repository;\n'
        '    }\n'
        '\n'
        '    public Optional<User> findById(long id) {\n'
        '        return repository.findById(id);\n'
        '    }\n'
        '\n'
        '    public List<User> findAll() {\n'
        '        return repository.findAll();\n'
        '    }\n'
        '\n'
        '    public User create(String name, String email) {\n'
        '        User user = new User(name, email);\n'
        '        return repository.save(user);\n'
        '    }\n'
        '\n'
        '    public void delete(long id) {\n'
        '        repository.deleteById(id);\n'
        '    }\n'
        '}\n'
    )


@pytest.fixture
def sample_xml_content():
    """Return sample XML config content as a string."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<beans xmlns="http://www.springframework.org/schema/beans">\n'
        '\n'
        '    <bean id="dataSource" class="org.apache.commons.dbcp2.BasicDataSource">\n'
        '        <property name="driverClassName" value="com.mysql.cj.jdbc.Driver"/>\n'
        '        <property name="url" value="jdbc:mysql://localhost:3306/mydb"/>\n'
        '        <property name="username" value="admin"/>\n'
        '    </bean>\n'
        '\n'
        '    <bean id="userService" class="com.example.service.UserService">\n'
        '        <constructor-arg ref="dataSource"/>\n'
        '    </bean>\n'
        '\n'
        '</beans>\n'
    )


@pytest.fixture
def sample_properties_content():
    """Return sample .properties file content as a string."""
    return (
        '# Application configuration\n'
        'app.name=KT Debug Assistant\n'
        'app.version=1.0.0\n'
        'app.port=8000\n'
        '\n'
        '# Database settings\n'
        'db.host=localhost\n'
        'db.port=3306\n'
        'db.name=mydb\n'
        'db.pool.size=10\n'
        '\n'
        '# Logging\n'
        'log.level=INFO\n'
        'log.file=/var/log/app.log\n'
    )


@pytest.fixture
def sample_md_content():
    """Return sample markdown content as a string."""
    return (
        '# Sample Project\n'
        '\n'
        '## Overview\n'
        '\n'
        'This is a sample project used for testing the KT & Debug Assistant.\n'
        '\n'
        '## Getting Started\n'
        '\n'
        'Install dependencies and run the application.\n'
        '\n'
        '## Architecture\n'
        '\n'
        'The project follows a layered architecture with service and repository layers.\n'
        '\n'
        '## Contributing\n'
        '\n'
        'Please submit pull requests for any improvements.\n'
    )


@pytest.fixture
def sample_python_content():
    """Return sample Python source code as a string."""
    return (
        '"""Sample Python module for testing."""\n'
        '\n'
        'from dataclasses import dataclass\n'
        '\n'
        '\n'
        '@dataclass\n'
        'class Item:\n'
        '    """Represents an inventory item."""\n'
        '\n'
        '    name: str\n'
        '    quantity: int\n'
        '    price: float\n'
        '\n'
        '    def total_value(self) -> float:\n'
        '        return self.quantity * self.price\n'
        '\n'
        '\n'
        'def calculate_discount(price: float, percent: float) -> float:\n'
        '    """Apply a percentage discount to a price."""\n'
        '    if percent < 0 or percent > 100:\n'
        '        raise ValueError("Discount percent must be between 0 and 100")\n'
        '    return price * (1 - percent / 100)\n'
        '\n'
        '\n'
        'def format_currency(amount: float) -> str:\n'
        '    """Format a float as a currency string."""\n'
        '    return f"${amount:,.2f}"\n'
    )
