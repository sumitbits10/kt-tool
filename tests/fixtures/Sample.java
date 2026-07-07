package com.example.service;

import java.util.List;
import java.util.Optional;

/**
 * Sample service for managing users.
 */
public class UserService {

    private final UserRepository repository;

    public UserService(UserRepository repository) {
        this.repository = repository;
    }

    public Optional<User> findById(long id) {
        return repository.findById(id);
    }

    public List<User> findAll() {
        return repository.findAll();
    }

    public User create(String name, String email) {
        User user = new User(name, email);
        return repository.save(user);
    }

    public void delete(long id) {
        repository.deleteById(id);
    }
}
