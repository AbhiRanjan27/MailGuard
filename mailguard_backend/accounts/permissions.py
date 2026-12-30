from rest_framework import permissions


class IsScanOwner(permissions.BasePermission):
    """Ensure users can only access or delete their own scan records."""

    def has_object_permission(self, request, view, obj):
        if request.user and request.user.is_staff:
            return True
        return obj.user_id is not None and obj.user_id == request.user.id
